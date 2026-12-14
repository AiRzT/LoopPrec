"""Time-domain Biot MPM inference with Schur-scaled restarted neural FGMRES."""
from __future__ import annotations

import math
from dataclasses import dataclass
from operator import index

import numpy as np
import torch

from looped_mpm.mpm_physics import solve_dispersion
from realistic_3d.realistic_models_3d import (
    RealisticDualLoopMPM3D,
    make_warm_start_roller_3d,
    pack_real_4,
    unpack_real_4_roller,
)
from realistic_3d.realistic_mpm_3d import RealisticTimeFlume3DConfig, StretchedMPMGeometry3D
from realistic_3d.realistic_time_mpm_3d import BatchedRealisticTimeMPM3D


@dataclass(frozen=True)
class LiqExpSpec:
    """Low-permeability case in SI units. Set k_soil to hydraulic conductivity (m/s)."""

    case_id: str
    lx: float
    ly: float
    hs: float
    water_depth: float
    period: float
    p0_pa: float
    kw: float
    k_soil: float
    G0: float
    nu: float
    storage: float
    gamma_w: float
    gamma_sub: float
    k0_lat: float           # 1.0 for vertical sigma'_v0 (Sassa), 0.41 for mean p' = gamma'*z*(1+2*K0)/3 (Sumer Eq. 1)
    sigma_floor: float
    has_pipe: bool
    pipe_radius: float
    xc: float
    zc: float
    c_rate: float
    csr_th: float
    c_half: float
    ru_max: float
    alpha_soft: float
    beta_fb: float          # Effective-stress CSR feedback factor (0.0 for Sumer, 0.80 for Sassa progressive LLF)
    q_gain: float           # Undrained elastoplastic tangent-softening source factor
    steps_per_wave: int
    n_waves: int
    ramp_waves: float = 1.0
    nx_node: int = 40
    ny_node: int = 12
    nz_node: int = 20
    alpha_x: float = 2.90
    alpha_z: float = 1.45

    @property
    def m_v(self) -> float:
        return (1.0 - 2.0 * self.nu) / (2.0 * self.G0 * (1.0 - self.nu))

    @property
    def sigma_factor(self) -> float:
        return (1.0 + 2.0 * self.k0_lat) / 3.0


def build_liq_geom_and_masks(spec: LiqExpSpec):
    tcfg = RealisticTimeFlume3DConfig(
        lx=spec.lx, ly=spec.ly, hs=spec.hs, water_depth=spec.water_depth,
        pipe_radius=spec.pipe_radius if spec.has_pipe else 0.001,
        nx_node=spec.nx_node, ny_node=spec.ny_node, nz_node=spec.nz_node,
        alpha_x=spec.alpha_x if spec.has_pipe else 0.01,
        alpha_z=spec.alpha_z,
        shear_modulus=spec.G0, poisson=spec.nu, gamma_w=spec.gamma_w,
        storage=spec.storage, gamma_sub=spec.gamma_sub, sigma_v0_min=spec.sigma_floor,
        steps_per_wave=spec.steps_per_wave,
        csr_rate=spec.c_rate, csr_half=spec.c_half,
        max_damage_ru=spec.ru_max, softening_alpha=spec.alpha_soft,
    )
    geom = StretchedMPMGeometry3D(tcfg)
    if spec.has_pipe:
        case = {
            "log10k": np.full((geom.nz_c, geom.ny_c, geom.nx_c), math.log10(spec.k_soil), dtype=np.float32),
            "period": spec.period, "water_depth": spec.water_depth, "wave_height": 0.1,
            "p0_pa": spec.p0_pa, "xc": spec.xc, "zc": spec.zc, "kw": spec.kw, "kx": spec.kw, "ky": 0.0,
        }
        info = geom.case_masks_and_params(case)
    else:
        vol_mp = geom.mp_vol_full.copy()
        kr_mp = np.ones(geom.n_mp, dtype=np.float64)
        nodal_vol = geom.nodal_vol_full.copy()
        active_node = np.ones(geom.n_nodes, dtype=bool)
        u_free = (~geom.is_bottom) & (~geom.is_side_x)
        v_free = (~geom.is_bottom) & (~geom.is_side_y)
        w_free = ~geom.is_bottom
        flu_free = ~geom.is_top
        pen_conn = np.zeros((1, 8), dtype=np.int64)
        pen_N = np.zeros((1, 8), dtype=np.float64)
        pen_w = np.zeros((1,), dtype=np.float64)
        info = {
            "vol_mp": vol_mp, "kr_mp": kr_mp, "mean_log10k": math.log10(spec.k_soil),
            "nodal_vol": nodal_vol, "active_node": active_node,
            "u_free": u_free, "v_free": v_free, "w_free": w_free, "flu_free": flu_free,
            "pen_conn": pen_conn, "pen_N": pen_N, "pen_w": pen_w,
        }
    return tcfg, geom, info


def sumer_test10_spec() -> LiqExpSpec:
    """Sumer Test 10 configuration used in the Phase B driver (224 steps)."""
    kw_s = solve_dispersion(2.0 * math.pi / 1.60, 0.42)
    p0_s = 9810.0 * 0.166 / (2.0 * math.cosh(kw_s * 0.42))
    return LiqExpSpec(
        case_id="Sumer2006_Test10_Exp",
        lx=0.90, ly=0.60, hs=0.17, water_depth=0.42, period=1.60, p0_pa=p0_s, kw=kw_s,
        k_soil=1.0e-6, G0=1.92e6, nu=0.29, storage=1.0e-8, gamma_w=9810.0,
        gamma_sub=10730.0, k0_lat=0.41, sigma_floor=100.0,
        has_pipe=True, pipe_radius=0.04, xc=0.0, zc=0.085,
        c_rate=0.58, csr_th=0.02, c_half=0.025, ru_max=0.98, alpha_soft=0.40,
        beta_fb=0.0, q_gain=1.35,
        steps_per_wave=16, n_waves=14, ramp_waves=1.5,
        nx_node=40, ny_node=12, nz_node=20, alpha_x=2.60, alpha_z=1.35,
    )


def restarted_neural_fgmres_time_3d(
    tmpm: BatchedRealisticTimeMPM3D,
    u_n, v_n, w_n, q_n, fw_next, bq_n, qdir_next, g_mp_n, cb,
    dl_model: RealisticDualLoopMPM3D,
    pre,
    mv_G0: float,
    a_bdf: float = 1.5,
    m_inner: int = 64,
    max_restarts: int = 3,
    rel_tol: float = 1.5e-3,
):
    """Schur-scaled flexible GMRES for one case with a learned V-cycle.

    The operator/preconditioner use float32. Orthogonalization uses two-pass
    classical Gram-Schmidt in float64, with a float64 projected least squares
    solve. The pressure diagonal includes an approximate compliance term.
    """
    dev = u_n.device
    gates = dl_model.encode_step_context(pre["step_feats"])
    pre_eff = dict(pre)
    pre_eff["dp"] = pre["dp"] + a_bdf * cb["ce_num"].view(-1, 1, 1, 1) * mv_G0 * cb["nodal_vol"]

    # Compute exact RHS reference norm (zero-solution residual with q_dir applied)
    z_zero = torch.zeros_like(u_n)
    q_dir_only = torch.where(tmpm.is_top.unsqueeze(0), qdir_next, z_zero)
    r_ref = pack_real_4(*tmpm.preconditioned_residual(z_zero, z_zero, z_zero, q_dir_only, fw_next, bq_n, g_mp_n, cb, pre_eff))
    b_norm = max(float(r_ref.to(torch.float64).norm().item()), 1e-20)

    u, v, w, q = make_warm_start_roller_3d(u_n, v_n, w_n, q_n, qdir_next, cb, tmpm.is_top)
    r4 = pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, cb, pre_eff))
    beta0 = float(r4.to(torch.float64).norm().item())
    if beta0 / b_norm <= rel_tol:
        return u, v, w, q, 0

    N = r4.numel()
    total_iters = 0
    for _cyc in range(max_restarts):
        if _cyc > 0:
            r4 = pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, cb, pre_eff))
        v_cur = r4.reshape(-1).to(torch.float64)
        beta = float(v_cur.norm().item())
        if beta / b_norm <= rel_tol or beta < 1e-20:
            break
        V = torch.empty((m_inner + 1, N), dtype=torch.float64, device=dev)
        V[0] = v_cur / beta
        Z = []
        H = torch.zeros((m_inner + 1, m_inner), dtype=torch.float64, device=dev)
        m_act = 0
        for j in range(m_inner):
            total_iters += 1
            m_act = j + 1
            vj_4 = V[j].to(torch.float32).view_as(r4)
            rms = vj_4.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            z4 = rms * dl_model.apply_vcycle(vj_4 / rms.clamp_min(1e-20), gates)
            zu, zv, zw, zq = unpack_real_4_roller(z4, cb)
            Z.append((zu, zv, zw, zq))

            azu, azv, azw, azq = tmpm.apply_operator(zu, zv, zw, zq, g_mp_n, cb, a_bdf=a_bdf)
            z0 = torch.zeros_like(azu)
            w_vec = pack_real_4(
                torch.where(cb["u_free"], azu / pre_eff["du"], z0),
                torch.where(cb["v_free"], azv / pre_eff["dv"], z0),
                torch.where(cb["w_free"], azw / pre_eff["dw"], z0),
                torch.where(cb["flu_free"], azq / pre_eff["dp"], z0),
            ).reshape(-1).to(torch.float64)

            # Two-pass classical Gram-Schmidt on the current basis.
            Vj = V[: j + 1]
            h1 = torch.mv(Vj, w_vec)
            w_vec = w_vec - torch.mv(Vj.T, h1)
            h2 = torch.mv(Vj, w_vec)
            w_vec = w_vec - torch.mv(Vj.T, h2)
            H[: j + 1, j] = h1 + h2
            h_next = float(w_vec.norm().item())
            H[j + 1, j] = h_next
            if h_next < 1e-13 * max(beta, 1.0):
                break
            V[j + 1] = w_vec / h_next
            if (j + 1) % 4 == 0 or j == m_inner - 1:
                H_np = H[: j + 2, : j + 1].cpu().numpy()
                e1 = np.zeros(j + 2, dtype=np.float64)
                e1[0] = beta
                y, _, _, _ = np.linalg.lstsq(H_np, e1, rcond=1e-12)
                if float(np.linalg.norm(e1 - H_np @ y)) / b_norm <= rel_tol:
                    break

        H_np = H[: m_act + 1, :m_act].cpu().numpy()
        e1 = np.zeros(m_act + 1, dtype=np.float64)
        e1[0] = beta
        y, _, _, _ = np.linalg.lstsq(H_np, e1, rcond=1e-12)
        for j in range(m_act):
            yj = float(y[j])
            u = u + yj * Z[j][0]
            v = v + yj * Z[j][1]
            w = w + yj * Z[j][2]
            q = q + yj * Z[j][3]
        if float(np.linalg.norm(e1 - H_np @ y)) / b_norm <= rel_tol:
            break
    return u, v, w, q, total_iters


@torch.no_grad()
def solve_low_permeability(
    spec: LiqExpSpec,
    model: RealisticDualLoopMPM3D,
    *,
    steps: int | None = None,
) -> dict:
    """Advance one case using a trained float32 model on its current device.

    steps truncates the configured run while preserving the original time step.
    Nodal u, v, w and q include the initial state along (time, z, y, x).
    Multiply q by p0_pa for pressure (Pa) and u, v, w by p0_pa/G0 for
    displacements (m). Grid coordinates are in metres and times are in seconds.
    iterations sums the two Krylov solves in each time step. min_g is the
    minimum final G/G0 over active material points.
    """
    dev = next(model.parameters()).device
    n_configured = spec.steps_per_wave * spec.n_waves
    n_steps = n_configured if steps is None else index(steps)
    if not 0 <= n_steps <= n_configured:
        raise ValueError(f"steps must be between 0 and {n_configured}")
    tcfg, geom, info = build_liq_geom_and_masks(spec)
    vol, kr = info["vol_mp"], info["kr_mp"]
    p_conn, p_N, p_w = info["pen_conn"], info["pen_N"], info["pen_w"]
    sh = (geom.nz_n, geom.ny_n, geom.nx_n)
    dt = spec.period / spec.steps_per_wave
    omega = 2.0 * math.pi / spec.period
    cp_base = spec.gamma_w * spec.storage / (dt * spec.k_soil)
    ce_base = spec.gamma_w / (dt * spec.k_soil * spec.G0)
    mv_G0 = spec.m_v * spec.G0
    sig0_mp = np.maximum(spec.gamma_sub * spec.sigma_factor * (spec.hs - geom.mp_z), spec.sigma_floor)
    times = (np.arange(n_steps + 1, dtype=np.float64) * dt).astype(np.float32)

    tmpm = BatchedRealisticTimeMPM3D(geom, tcfg, dev)
    cb = {
        "vol_mp": torch.tensor(vol[None, :], dtype=torch.float32, device=dev),
        "kr_mp": torch.tensor(kr[None, :], dtype=torch.float32, device=dev),
        "pen_conn": torch.tensor(p_conn[None, :, :], dtype=torch.long, device=dev),
        "pen_N": torch.tensor(p_N[None, :, :], dtype=torch.float32, device=dev),
        "pen_w": torch.tensor(p_w[None, :], dtype=torch.float32, device=dev),
        "cp_num": torch.tensor([cp_base], dtype=torch.float32, device=dev),
        "ce_num": torch.tensor([ce_base], dtype=torch.float32, device=dev),
        "p0_pa": torch.tensor([spec.p0_pa], dtype=torch.float32, device=dev),
        "period": torch.tensor([spec.period], dtype=torch.float32, device=dev),
        "u_free": torch.tensor(info["u_free"].reshape(sh)[None], device=dev),
        "v_free": torch.tensor(info["v_free"].reshape(sh)[None], device=dev),
        "w_free": torch.tensor(info["w_free"].reshape(sh)[None], device=dev),
        "flu_free": torch.tensor(info["flu_free"].reshape(sh)[None], device=dev),
        "active_node": torch.tensor(info["active_node"].reshape(sh)[None], device=dev),
        "nodal_vol": torch.tensor(info["nodal_vol"].reshape(sh)[None], dtype=torch.float32, device=dev),
    }
    sig0_t = torch.tensor(sig0_mp[None, :], dtype=torch.float32, device=dev)

    u_op = torch.zeros((1,) + sh, dtype=torch.float32, device=dev)
    v_op = u_op.clone()
    w_op = u_op.clone()
    q_op = u_op.clone()
    u_prev_op = u_op.clone()
    v_prev_op = v_op.clone()
    w_prev_op = w_op.clone()
    q_prev_op = q_op.clone()
    qp_p = torch.zeros((1, geom.n_mp), dtype=torch.float32, device=dev)
    ev_p = qp_p.clone()
    qp_c = qp_p.clone()
    ev_c = qp_p.clone()
    ru_t = qp_p.clone()
    g_t = torch.ones_like(qp_p)
    rr1 = qp_p.clone()
    u_hist_op = [u_op[0].cpu().numpy()]
    v_hist_op = [v_op[0].cpu().numpy()]
    w_hist_op = [w_op[0].cpu().numpy()]
    q_hist_op = [q_op[0].cpu().numpy()]
    iters_list = []
    for step in range(n_steps):
        t_next = (step + 1) * dt
        ramp = 0.5 * (1.0 - math.cos(math.pi * min(1.0, t_next / (spec.ramp_waves * spec.period))))
        q_face = ramp * np.sin(omega * t_next - spec.kw * geom.top_face_x)
        fw_top = np.zeros(geom.n_nodes, dtype=np.float64)
        np.add.at(fw_top, geom.top_face_nodes, -(geom.top_face_w * q_face)[:, None] * geom.top_face_N)
        q_dir = np.zeros(geom.n_nodes, dtype=np.float64)
        q_dir[geom.is_top] = ramp * np.sin(omega * t_next - spec.kw * geom.node_xyz[geom.is_top, 0])
        fw_t = torch.as_tensor(fw_top.reshape(1, *sh), dtype=torch.float32, device=dev)
        qdir_t = torch.as_tensor(q_dir.reshape(1, *sh), dtype=torch.float32, device=dev)
        a_bdf = 1.0 if step == 0 else 1.5
        u_ws = 2.0 * u_op - u_prev_op if step >= 1 else u_op
        v_ws = 2.0 * v_op - v_prev_op if step >= 1 else v_op
        w_ws = 2.0 * w_op - w_prev_op if step >= 1 else w_op
        q_ws = 2.0 * q_op - q_prev_op if step >= 1 else q_op
        u_prev_op, v_prev_op, w_prev_op, q_prev_op = u_op, v_op, w_op, q_op

        rr_use_t = rr1
        g_use_t = g_t
        ru_prev_t = ru_t
        u_s, v_s, w_s, q_s = u_ws, v_ws, w_ws, q_ws
        step_it = 0
        for _pic in range(2):
            q_src_t = ce_base * spec.q_gain * (mv_G0 / g_use_t) * (sig0_t / spec.p0_pa) * (rr_use_t * dt)
            if step >= 1:
                rhs_mp_t = cb["vol_mp"] * (cp_base * (2.0 * qp_c - 0.5 * qp_p) + ce_base * (2.0 * ev_c - 0.5 * ev_p) + q_src_t)
            else:
                rhs_mp_t = cb["vol_mp"] * (cp_base * qp_c + ce_base * ev_c + q_src_t)
            bq_t = tmpm._p2g(rhs_mp_t, tmpm.N).view(1, *sh)
            pre = tmpm.precompute_step(cb, g_use_t, a_bdf=a_bdf)
            u_s, v_s, w_s, q_s, n_it = restarted_neural_fgmres_time_3d(
                tmpm, u_s, v_s, w_s, q_s, fw_t, bq_t, qdir_t, g_use_t, cb,
                model, pre=pre, mv_G0=mv_G0, a_bdf=a_bdf, m_inner=72, max_restarts=2, rel_tol=4.0e-4,
            )
            step_it += n_it
            q_n_t, ev_n_t, tau_t = tmpm.gather_particle_q_ev_tau(u_s, v_s, w_s, q_s, g_use_t)
            p_pos_t = (spec.p0_pa * q_n_t).clamp_min(0.0)
            sig_eff_t = torch.maximum(sig0_t - spec.beta_fb * p_pos_t, 0.18 * sig0_t)
            csr_t = (spec.p0_pa * tau_t) / sig_eff_t
            exc_t = (csr_t - spec.csr_th).clamp_min(0.0)
            exc2_t = exc_t.square()
            rr_next = torch.where(
                cb["vol_mp"] > 0.0,
                (spec.c_rate / spec.period) * (exc2_t / (spec.c_half + exc2_t)) * (spec.ru_max - ru_prev_t).clamp_min(0.0),
                torch.zeros_like(ru_prev_t),
            )
            ru_n_t = (ru_prev_t + 0.5 * (rr1 + rr_next) * dt).clamp(0.0, spec.ru_max)
            g_n_t = 1.0 - spec.alpha_soft * ru_n_t
            rr_use_t = rr_next
            g_use_t = g_n_t

        iters_list.append(step_it)
        u_op, v_op, w_op, q_op = u_s, v_s, w_s, q_s
        qp_p, ev_p = qp_c, ev_c
        qp_c, ev_c = q_n_t, ev_n_t
        ru_t = ru_n_t
        g_t = g_n_t
        rr1 = rr_next
        u_hist_op.append(u_op[0].cpu().numpy())
        v_hist_op.append(v_op[0].cpu().numpy())
        w_hist_op.append(w_op[0].cpu().numpy())
        q_hist_op.append(q_op[0].cpu().numpy())
    return {
        "times": times,
        "p0_pa": float(spec.p0_pa),
        "G0_pa": float(spec.G0),
        "x_nodes": geom.x_nodes_1d,
        "y_nodes": geom.y_nodes_1d,
        "z_nodes": geom.z_nodes_1d,
        "active_node": info["active_node"].reshape(sh),
        "u": np.stack(u_hist_op),
        "v": np.stack(v_hist_op),
        "w": np.stack(w_hist_op),
        "q": np.stack(q_hist_op),
        "iterations": np.asarray(iters_list, dtype=np.int64),
        "min_g": float(g_t[cb["vol_mp"] > 0].min().item()),
    }
