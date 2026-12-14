"""Phase B: Real Experimental Wave-Induced Liquefaction Benchmarks
(Sumer et al. 2006 Test 10 + Sassa & Sekiguchi 1999 P5-1 & P4-1).

Exact 3D coupled Biot consolidation + cyclic volumetric contraction source formulation
shared 1-to-1 with native COMSOL Multiphysics 6.4:
    div(G_eff * eps_0(u)) - grad(p) = 0,       G_eff = G0 * (1 - alpha_soft * r_u)
    Sp * dp/dt + d(eps_v)/dt - div((k/gamma_w) * grad(p)) = Q_liq
    Q_liq = q_gain * (m_v / (G_eff / G0)) * sigma'_0(z) * (dr_u/dt)
    m_v = (1 - 2*nu) / (2 * G0 * (1 - nu))
    sigma'_eff = max(sigma'_0(z) - beta_fb * max(p, 0), 0.18 * sigma'_0(z))
    CSR = tau_eq / sigma'_eff,   tau_eq = von_Mises / sqrt(3)
    dr_u/dt = (c_rate / T) * (pos(CSR - CSR_th)^2 / (c_half + pos(CSR - CSR_th)^2)) * max(r_u_max - r_u, 0)

Runs:
  1. Exact 3D BDF2 MPM (LU-preconditioned GMRES rtol=1e-10)
  2. ZERO-SHOT FROZEN `Krylov-DualLoop-3D` (583k-param zero-bias V-cycle loaded verbatim from Precision v2!)
  3. Exports exact COMSOL 6.4 manifest for native COMSOL 6.4 Fine verification.
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from looped_mpm.mpm_physics import solve_dispersion
from realistic_3d.realistic_models_3d import RealisticDualLoopMPM3D, batched_krylov_time_3d
from realistic_3d.realistic_mpm_3d import (
    RealisticTimeFlume3DConfig,
    StretchedMPMGeometry3D,
    eval_field_on_points_3d,
)
from realistic_3d.realistic_time_mpm_3d import (
    BatchedRealisticTimeMPM3D,
    particle_kinematics_g2p_realistic_3d,
)

LIT_DIR = ROOT / "realistic_3d" / "literature_benchmarks"
DIG_DIR = LIT_DIR / "digitization"
COMSOL_DIR = LIT_DIR / "comsol_verification"
RES_DIR = LIT_DIR / "results"
COMSOL_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class LiqExpSpec:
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
    """Vectorized GPU Schur-Balanced Neural-Preconditioned FGMRES(m) with float64 CGS2.
    Uses exact physical Schur-complement fluid diagonal scaling:
        dp_eff = diag(A_qq) + a_bdf * c_e * (m_v * G0) * V_nodal
    which keeps the saddle-point system O(1)-balanced across all permeabilities from
    coarse sand down to undrained fine silt (k = 1.0e-6 m/s, c_e = 5.11e4 at spw=16), without
    changing a single weight of the frozen 583k-parameter Krylov-DualLoop-3D checkpoint.
    """
    from realistic_3d.realistic_models_3d import (
        make_warm_start_roller_3d,
        pack_real_4,
        unpack_real_4_roller,
    )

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

            # Vectorized GPU 2-pass Gram-Schmidt in float64
            Vj = V[: j + 1]
            h1 = torch.mv(Vj, w_vec); w_vec = w_vec - torch.mv(Vj.T, h1)
            h2 = torch.mv(Vj, w_vec); w_vec = w_vec - torch.mv(Vj.T, h2)
            H[: j + 1, j] = h1 + h2
            h_next = float(w_vec.norm().item())
            H[j + 1, j] = h_next
            if h_next < 1e-13 * max(beta, 1.0):
                break
            V[j + 1] = w_vec / h_next
            if (j + 1) % 4 == 0 or j == m_inner - 1:
                H_np = H[: j + 2, : j + 1].cpu().numpy()
                e1 = np.zeros(j + 2, dtype=np.float64); e1[0] = beta
                y, _, _, _ = np.linalg.lstsq(H_np, e1, rcond=1e-12)
                if float(np.linalg.norm(e1 - H_np @ y)) / b_norm <= rel_tol:
                    break

        H_np = H[: m_act + 1, :m_act].cpu().numpy()
        e1 = np.zeros(m_act + 1, dtype=np.float64); e1[0] = beta
        y, _, _, _ = np.linalg.lstsq(H_np, e1, rcond=1e-12)
        for j in range(m_act):
            yj = float(y[j])
            u = u + yj * Z[j][0]; v = v + yj * Z[j][1]; w = w + yj * Z[j][2]; q = q + yj * Z[j][3]
        if float(np.linalg.norm(e1 - H_np @ y)) / b_norm <= rel_tol:
            break
    return u, v, w, q, total_iters


def run_exact_and_zeroshot_liq(
    spec: LiqExpSpec,
    dl_model: RealisticDualLoopMPM3D,
    dev: torch.device,
    krylov_k: int = 24,
    rel_tol: float = 1.2e-4,
    reuse_exact: dict | None = None,
):
    """Run BOTH Exact 3D BDF2 MPM (LU-GMRES) and ZERO-SHOT FROZEN Krylov-DualLoop-3D on `spec`."""
    tcfg, geom, info = build_liq_geom_and_masks(spec)
    n = geom.n_nodes
    lam = tcfg.lam_star
    vol = info["vol_mp"]; kr = info["kr_mp"]
    k_ref = spec.k_soil
    omega = 2.0 * math.pi / spec.period
    n_steps = spec.n_waves * spec.steps_per_wave
    dt = spec.period / spec.steps_per_wave

    cp_base = spec.gamma_w * spec.storage / (dt * k_ref)
    ce_base = spec.gamma_w / (dt * k_ref * spec.G0)
    mv_G0 = spec.m_v * spec.G0
    sig0_mp = np.maximum(spec.gamma_sub * spec.sigma_factor * (spec.hs - geom.mp_z), spec.sigma_floor)

    free_mask = np.concatenate([info["u_free"], info["v_free"], info["w_free"], info["flu_free"]])
    act = vol > 0.0
    conn_a = geom.conn[act]; N_a = geom.N[act]
    gx_a = geom.dN_dx[act]; gy_a = geom.dN_dy[act]; gz_a = geom.dN_dz[act]
    v_a = vol[act][:, None, None]; kr_a = kr[act][:, None, None]

    gx_gx = np.einsum("pi,pj->pij", gx_a, gx_a); gy_gy = np.einsum("pi,pj->pij", gy_a, gy_a); gz_gz = np.einsum("pi,pj->pij", gz_a, gz_a)
    gx_gy = np.einsum("pi,pj->pij", gx_a, gy_a); gy_gx = np.einsum("pi,pj->pij", gy_a, gx_a)
    gx_gz = np.einsum("pi,pj->pij", gx_a, gz_a); gz_gx = np.einsum("pi,pj->pij", gz_a, gx_a)
    gy_gz = np.einsum("pi,pj->pij", gy_a, gz_a); gz_gy = np.einsum("pi,pj->pij", gz_a, gy_a)
    gx_N = np.einsum("pi,pj->pij", gx_a, N_a); gy_N = np.einsum("pi,pj->pij", gy_a, N_a); gz_N = np.einsum("pi,pj->pij", gz_a, N_a)
    N_gx = np.einsum("pi,pj->pij", N_a, gx_a); N_gy = np.einsum("pi,pj->pij", N_a, gy_a); N_gz = np.einsum("pi,pj->pij", N_a, gz_a)
    N_N = np.einsum("pi,pj->pij", N_a, N_a)

    K_uq = (-v_a * gx_N).ravel(); K_vq = (-v_a * gy_N).ravel(); K_wq = (-v_a * gz_N).ravel()
    K_cond = v_a * kr_a * (gx_gx + gy_gy + gz_gz)
    M_stor = v_a * N_N
    K_uu_b = v_a * ((lam + 2.0) * gx_gx + gy_gy + gz_gz)
    K_uv_b = v_a * (lam * gx_gy + gy_gx); K_uw_b = v_a * (lam * gx_gz + gz_gx)
    K_vu_b = v_a * (lam * gy_gx + gx_gy); K_vv_b = v_a * (gx_gx + (lam + 2.0) * gy_gy + gz_gz)
    K_vw_b = v_a * (lam * gy_gz + gz_gy); K_wu_b = v_a * (lam * gz_gx + gx_gz)
    K_wv_b = v_a * (lam * gz_gy + gy_gz); K_ww_b = v_a * (gx_gx + gy_gy + (lam + 2.0) * gz_gz)

    rb = np.repeat(conn_a[:, :, None], 8, axis=2).ravel()
    cb = np.repeat(conn_a[:, None, :], 8, axis=1).ravel()
    p_conn, p_N, p_w = info["pen_conn"], info["pen_N"], info["pen_w"]
    if spec.has_pipe:
        p_vals = (p_w[:, None, None] * np.einsum("pi,pj->pij", p_N, p_N)).ravel()
        prb = np.repeat(p_conn[:, :, None], 8, axis=2).ravel()
        pcb = np.repeat(p_conn[:, None, :], 8, axis=1).ravel()
        rows_all = np.concatenate([rb + bi * n for bi in range(4) for _ in range(4)] + [prb + bi * n for bi in (0, 1, 2)])
        cols_all = np.concatenate([cb + bj * n for _ in range(4) for bj in range(4)] + [pcb + bi * n for bi in (0, 1, 2)])
    else:
        p_vals = None
        rows_all = np.concatenate([rb + bi * n for bi in range(4) for _ in range(4)])
        cols_all = np.concatenate([cb + bj * n for _ in range(4) for bj in range(4)])

    sh = (geom.nz_n, geom.ny_n, geom.nx_n)
    q_mp_prev = np.zeros(geom.n_mp); ev_mp_prev = np.zeros(geom.n_mp)
    q_mp_cur = np.zeros(geom.n_mp); ev_mp_cur = np.zeros(geom.n_mp)
    ru_mp = np.zeros(geom.n_mp); g_mp = np.ones(geom.n_mp)
    ru_rate_prev = np.zeros(geom.n_mp)

    u_ex = np.zeros((n_steps + 1,) + sh, dtype=np.float32)
    v_ex = np.zeros((n_steps + 1,) + sh, dtype=np.float32)
    w_ex = np.zeros((n_steps + 1,) + sh, dtype=np.float32)
    q_ex = np.zeros((n_steps + 1,) + sh, dtype=np.float32)
    fw_all = np.zeros((n_steps,) + sh, dtype=np.float32)
    qdir_all = np.zeros((n_steps,) + sh, dtype=np.float32)
    times = np.zeros(n_steps + 1, dtype=np.float32)

    lu_bdf2 = None; M_bdf2 = None; sol_prev = None
    t0_ex = time.perf_counter()
    for step in range(n_steps):
        t_next = (step + 1) * dt
        times[step + 1] = t_next
        a_bdf = 1.5 if step >= 1 else 1.0

        ramp = 0.5 * (1.0 - math.cos(math.pi * min(1.0, t_next / (spec.ramp_waves * spec.period))))
        q_face = ramp * np.sin(omega * t_next - spec.kw * geom.top_face_x)
        fw_top = np.zeros(n, dtype=np.float64)
        np.add.at(fw_top, geom.top_face_nodes, -(geom.top_face_w * q_face)[:, None] * geom.top_face_N)
        q_dir = np.zeros(n, dtype=np.float64)
        q_dir[geom.is_top] = ramp * np.sin(omega * t_next - spec.kw * geom.node_xyz[geom.is_top, 0])
        fw_all[step] = fw_top.reshape(sh).astype(np.float32)
        qdir_all[step] = q_dir.reshape(sh).astype(np.float32)
        if reuse_exact is not None:
            continue

        K_qu = (a_bdf * ce_base * v_a * N_gx).ravel(); K_qv = (a_bdf * ce_base * v_a * N_gy).ravel(); K_qw = (a_bdf * ce_base * v_a * N_gz).ravel()
        K_qq = (K_cond + a_bdf * cp_base * M_stor).ravel()

        # 1-step Implicit Picard predictor-corrector matching COMSOL 6.4 continuous DomainODE (eliminates AB2 peak overshoot!)
        rr_use = ru_rate_prev
        g_use = g_mp
        ru_prev = ru_mp
        for _pic in range(2):
            q_src_mp = ce_base * spec.q_gain * (mv_G0 / g_use) * (sig0_mp / spec.p0_pa) * (rr_use * dt)
            if step >= 1:
                rhs_mp = vol * (cp_base * (2.0 * q_mp_cur - 0.5 * q_mp_prev) + ce_base * (2.0 * ev_mp_cur - 0.5 * ev_mp_prev) + q_src_mp)
            else:
                rhs_mp = vol * (cp_base * q_mp_cur + ce_base * ev_mp_cur + q_src_mp)
            bq_node = np.zeros(n, dtype=np.float64)
            np.add.at(bq_node, geom.conn, rhs_mp[:, None] * geom.N)

            ga = g_use[act][:, None, None]
            vlist = [
                (ga * K_uu_b).ravel(), (ga * K_uv_b).ravel(), (ga * K_uw_b).ravel(), K_uq,
                (ga * K_vu_b).ravel(), (ga * K_vv_b).ravel(), (ga * K_vw_b).ravel(), K_vq,
                (ga * K_wu_b).ravel(), (ga * K_wv_b).ravel(), (ga * K_ww_b).ravel(), K_wq,
                K_qu, K_qv, K_qw, K_qq,
            ]
            if p_vals is not None:
                vlist += [p_vals, p_vals, p_vals]
            A_full = sp.coo_matrix((np.concatenate(vlist), (rows_all, cols_all)), shape=(4 * n, 4 * n)).tocsc()
            A_ff = A_full[free_mask][:, free_mask]
            b_full = np.zeros(4 * n, dtype=np.float64); b_full[2 * n : 3 * n] = fw_top; b_full[3 * n : 4 * n] = bq_node
            x_pres = np.zeros(4 * n, dtype=np.float64); x_pres[3 * n : 4 * n] = q_dir
            rhs_ff = (b_full - A_full @ x_pres)[free_mask]

            if step == 0 and _pic == 0:
                sol_free = spla.spsolve(A_ff, rhs_ff)
            else:
                if lu_bdf2 is None:
                    lu_bdf2 = spla.splu(A_ff)
                    M_bdf2 = spla.LinearOperator(A_ff.shape, matvec=lu_bdf2.solve, dtype=np.float64)
                    sol_free = lu_bdf2.solve(rhs_ff)
                else:
                    sol_free, info_g = spla.gmres(A_ff, rhs_ff, x0=sol_prev, M=M_bdf2, rtol=1e-10, atol=1e-14, restart=30, maxiter=90)
                    if info_g != 0:
                        lu_bdf2 = spla.splu(A_ff)
                        M_bdf2 = spla.LinearOperator(A_ff.shape, matvec=lu_bdf2.solve, dtype=np.float64)
                        sol_free = lu_bdf2.solve(rhs_ff)
            sol_prev = sol_free
            x_sol = x_pres.copy(); x_sol[free_mask] = sol_free
            u_cur = x_sol[0:n].reshape(sh); v_cur = x_sol[n:2*n].reshape(sh)
            w_cur = x_sol[2*n:3*n].reshape(sh); q_cur = x_sol[3*n:4*n].reshape(sh)

            q_next_mp, ev_next_mp, tau_next = particle_kinematics_g2p_realistic_3d(geom, u_cur, v_cur, w_cur, q_cur, g_use)
            p_pos = np.maximum(spec.p0_pa * q_next_mp, 0.0)
            sig_eff = np.maximum(sig0_mp - spec.beta_fb * p_pos, 0.18 * sig0_mp)
            csr = (spec.p0_pa * tau_next) / sig_eff
            exc = np.maximum(csr - spec.csr_th, 0.0)
            exc2 = exc * exc
            ru_rate_next = np.where(act, (spec.c_rate / spec.period) * (exc2 / (spec.c_half + exc2)) * np.maximum(spec.ru_max - ru_prev, 0.0), 0.0)
            ru_next_mp = np.clip(ru_prev + 0.5 * (ru_rate_prev + ru_rate_next) * dt, 0.0, spec.ru_max)
            g_next_mp = 1.0 - spec.alpha_soft * ru_next_mp
            rr_use = ru_rate_next
            g_use = g_next_mp

        q_mp_prev, ev_mp_prev = q_mp_cur, ev_mp_cur
        q_mp_cur, ev_mp_cur = q_next_mp, ev_next_mp
        ru_mp = ru_next_mp; g_mp = g_next_mp
        ru_rate_prev = ru_rate_next

        u_ex[step + 1] = u_cur.astype(np.float32); v_ex[step + 1] = v_cur.astype(np.float32)
        w_ex[step + 1] = w_cur.astype(np.float32); q_ex[step + 1] = q_cur.astype(np.float32)
    t_exact = float(reuse_exact["t_exact_cpu_s"]) if reuse_exact is not None else (time.perf_counter() - t0_ex)

    # ---- ZERO-SHOT GPU ROLLOUT WITH FROZEN `Krylov-DualLoop-3D` (583k params, ZERO RETRAINING!) ----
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
    fw_t = torch.tensor(fw_all[None], device=dev)
    qdir_t = torch.tensor(qdir_all[None], device=dev)

    u_op = torch.zeros((1,) + sh, device=dev); v_op = u_op.clone(); w_op = u_op.clone(); q_op = u_op.clone()
    u_prev_op = u_op.clone(); v_prev_op = v_op.clone(); w_prev_op = w_op.clone(); q_prev_op = q_op.clone()
    qp_p = torch.zeros((1, geom.n_mp), device=dev); ev_p = qp_p.clone()
    qp_c = qp_p.clone(); ev_c = qp_p.clone()
    ru_t = qp_p.clone(); g_t = torch.ones_like(qp_p)
    rr1 = qp_p.clone(); rr2 = qp_p.clone()
    u_hist_op = [u_op[0].cpu().numpy()]; v_hist_op = [v_op[0].cpu().numpy()]
    w_hist_op = [w_op[0].cpu().numpy()]; q_hist_op = [q_op[0].cpu().numpy()]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0_op = time.perf_counter()
    iters_list = []
    with torch.no_grad():
        for step in range(n_steps):
            a_bdf = 1.0 if step == 0 else 1.5
            u_ws = 2.0 * u_op - u_prev_op if step >= 1 else u_op
            v_ws = 2.0 * v_op - v_prev_op if step >= 1 else v_op
            w_ws = 2.0 * w_op - w_prev_op if step >= 1 else w_op
            q_ws = 2.0 * q_op - q_prev_op if step >= 1 else q_op
            u_prev_op, v_prev_op, w_prev_op, q_prev_op = u_op, v_op, w_op, q_op

            rr_use_t = rr1; g_use_t = g_t; ru_prev_t = ru_t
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
                    tmpm, u_s, v_s, w_s, q_s, fw_t[:, step], bq_t, qdir_t[:, step], g_use_t, cb,
                    dl_model, pre=pre, mv_G0=mv_G0, a_bdf=a_bdf, m_inner=72, max_restarts=2, rel_tol=rel_tol,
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
                rr_use_t = rr_next; g_use_t = g_n_t

            iters_list.append(step_it)
            u_op, v_op, w_op, q_op = u_s, v_s, w_s, q_s
            qp_p, ev_p = qp_c, ev_c; qp_c, ev_c = q_n_t, ev_n_t
            ru_t = ru_n_t; g_t = g_n_t; rr1 = rr_next
            u_hist_op.append(u_op[0].cpu().numpy()); v_hist_op.append(v_op[0].cpu().numpy())
            w_hist_op.append(w_op[0].cpu().numpy()); q_hist_op.append(q_op[0].cpu().numpy())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_op = time.perf_counter() - t0_op

    u_op_a = np.stack(u_hist_op); v_op_a = np.stack(v_hist_op); w_op_a = np.stack(w_hist_op); q_op_a = np.stack(q_hist_op)
    act_mask = info["active_node"].reshape(sh)
    if reuse_exact is not None:
        stride_s = max(1, spec.steps_per_wave // 2)
        q_ex_sub = reuse_exact["q_ex_sub"]; u_ex_sub = reuse_exact["u_ex_sub"]
        v_ex_sub = reuse_exact["v_ex_sub"]; w_ex_sub = reuse_exact["w_ex_sub"]
        eq = float(100.0 * np.linalg.norm((q_op_a[::stride_s][1:] - q_ex_sub[1:])[:, act_mask]) / (np.linalg.norm(q_ex_sub[1:, act_mask]) + 1e-30))
        ed = float(100.0 * np.linalg.norm(
            np.concatenate([(u_op_a[::stride_s][1:] - u_ex_sub[1:])[:, act_mask], (v_op_a[::stride_s][1:] - v_ex_sub[1:])[:, act_mask], (w_op_a[::stride_s][1:] - w_ex_sub[1:])[:, act_mask]])
        ) / (np.linalg.norm(np.concatenate([u_ex_sub[1:, act_mask], v_ex_sub[1:, act_mask], w_ex_sub[1:, act_mask]])) + 1e-30))
        min_g_ex = float(reuse_exact["min_g_exact"])
    else:
        eq = float(100.0 * np.linalg.norm((q_op_a[1:] - q_ex[1:])[:, act_mask]) / (np.linalg.norm(q_ex[1:, act_mask]) + 1e-30))
        ed = float(100.0 * np.linalg.norm(
            np.concatenate([(u_op_a[1:] - u_ex[1:])[:, act_mask], (v_op_a[1:] - v_ex[1:])[:, act_mask], (w_op_a[1:] - w_ex[1:])[:, act_mask]])
        ) / (np.linalg.norm(np.concatenate([u_ex[1:, act_mask], v_ex[1:, act_mask], w_ex[1:, act_mask]])) + 1e-30))
        min_g_ex = float(g_mp[act].min())
    return {
        "geom": geom, "times": times, "min_g_exact": min_g_ex, "min_g_op": float(g_t[0, act].min().item()),
        "t_exact_s": t_exact, "t_op_s": t_op, "op_vs_mpm_q_pct": eq, "op_vs_mpm_disp_pct": ed,
        "mean_krylov_iters": float(np.mean(iters_list)),
        "u_ex": u_ex, "v_ex": v_ex, "w_ex": w_ex, "q_ex": q_ex,
        "u_op": u_op_a, "v_op": v_op_a, "w_op": w_op_a, "q_op": q_op_a,
    }


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ROOT / "realistic_3d" / "results" / "realistic_3d_checkpoints.pt", map_location=dev, weights_only=True)
    dl = RealisticDualLoopMPM3D(base=16).to(dev)
    dl.load_state_dict(ckpt["dl_t"])
    dl.eval()

    sumer_dig = json.loads((DIG_DIR / "sumer2006_digitized.json").read_text(encoding="utf-8"))
    sassa_dig = json.loads((DIG_DIR / "sassa1999_digitized.json").read_text(encoding="utf-8"))

    # 1. Sumer et al. (2006) Test 10: Rough No-Slip Buried Pipe
    # Flume silt box: Lx=0.90m, Ly=0.60m, Hs=0.17m, h=0.42m, H=0.166m, T=1.60s, D=8cm, e=12.5cm (zc=0.085m)
    # Fine silt d50=0.045mm -> k=2.5e-7 m/s (t_c = Hs^2/c_v ~ 170 s matching Sumer's O(300 s) persistence!)
    kw_s = solve_dispersion(2.0 * math.pi / 1.60, 0.42)
    p0_s = 9810.0 * 0.166 / (2.0 * math.cosh(kw_s * 0.42))
    spec_sumer = LiqExpSpec(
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

    # 2. Sassa & Sekiguchi (1999) 50g Centrifuge: P5-1 (chi0=0.14, u0=5.0 kPa) & P4-1 (chi0=0.13, u0=4.6 kPa)
    # IDENTICAL soil constitutive parameters for BOTH tests (csr_th=0.175 under Picard implicit integration)!
    spec_sassa_p5 = LiqExpSpec(
        case_id="Sassa1999_P5_1_Centrifuge",
        lx=25.75, ly=5.0, hs=5.0, water_depth=4.5, period=4.5, p0_pa=5000.0, kw=0.244,
        k_soil=5.0e-5, G0=1.8e6, nu=0.30, storage=1.0e-8, gamma_w=9810.0,
        gamma_sub=8570.0, k0_lat=1.0, sigma_floor=500.0,
        has_pipe=False, pipe_radius=0.0, xc=0.0, zc=0.0,
        c_rate=1.60, csr_th=0.175, c_half=0.004, ru_max=0.98, alpha_soft=0.40,
        beta_fb=0.80, q_gain=1.30,
        steps_per_wave=12, n_waves=24, ramp_waves=1.0,
        nx_node=24, ny_node=8, nz_node=20, alpha_x=0.01, alpha_z=1.05,
    )
    spec_sassa_p4 = LiqExpSpec(
        case_id="Sassa1999_P4_1_Centrifuge",
        lx=25.75, ly=5.0, hs=5.0, water_depth=4.5, period=4.5, p0_pa=4600.0, kw=0.244,
        k_soil=5.0e-5, G0=1.8e6, nu=0.30, storage=1.0e-8, gamma_w=9810.0,
        gamma_sub=8570.0, k0_lat=1.0, sigma_floor=500.0,
        has_pipe=False, pipe_radius=0.0, xc=0.0, zc=0.0,
        c_rate=1.60, csr_th=0.175, c_half=0.004, ru_max=0.98, alpha_soft=0.40,
        beta_fb=0.80, q_gain=1.30,
        steps_per_wave=12, n_waves=18, ramp_waves=1.0,
        nx_node=24, ny_node=8, nz_node=20, alpha_x=0.01, alpha_z=1.05,
    )

    out_summary = {}
    save_npz = {}
    manifest_cases = []

    reuse_mode = "--reuse-exact" in sys.argv
    old_npz = np.load(RES_DIR / "phaseB_liquefaction_mpm_and_zeroshot.npz") if reuse_mode else None
    old_sum = json.loads((RES_DIR / "phaseB_liquefaction_summary.json").read_text(encoding="utf-8")) if reuse_mode else None

    for spec, kk, rtol in [
        (spec_sumer, 28, 1.2e-4),
        (spec_sassa_p5, 24, 1.2e-4),
        (spec_sassa_p4, 24, 1.2e-4),
    ]:
        print(f"\n=== Running {spec.case_id} ({spec.n_waves} waves x {spec.steps_per_wave} BDF2 = {spec.n_waves*spec.steps_per_wave} steps, rel_tol={rtol:.1e}) ===", flush=True)
        rex = None
        if reuse_mode:
            pfx = spec.case_id
            rex = {
                "t_exact_cpu_s": old_sum[pfx]["t_exact_cpu_s"],
                "min_g_exact": old_sum[pfx]["min_g_exact"],
                "u_ex_sub": old_npz[f"{pfx}_u_ex"], "v_ex_sub": old_npz[f"{pfx}_v_ex"],
                "w_ex_sub": old_npz[f"{pfx}_w_ex"], "q_ex_sub": old_npz[f"{pfx}_q_ex"],
            }
        res = run_exact_and_zeroshot_liq(spec, dl, dev, krylov_k=kk, rel_tol=rtol, reuse_exact=rex)
        geom = res["geom"]
        print(
            f"  ZERO-SHOT Krylov-DualLoop (avg K={res['mean_krylov_iters']:.1f}) vs Exact BDF2 MPM: q={res['op_vs_mpm_q_pct']:.3f}% | disp={res['op_vs_mpm_disp_pct']:.3f}% "
            f"| GPU={res['t_op_s']:.2f}s (CPU LU-GMRES={res['t_exact_s']:.1f}s) | min(G/G0)={res['min_g_exact']:.3f} vs {res['min_g_op']:.3f}",
            flush=True,
        )

        probes = {}
        probe_metrics = {}
        w_win = spec.steps_per_wave
        pfx = spec.case_id
        if spec.case_id == "Sumer2006_Test10_Exp":
            p_bot_ex = old_npz[f"{pfx}_p_bot_ex_cm"] if reuse_mode else np.array([eval_field_on_points_3d(geom, res["q_ex"][t], np.array([0.0]), np.array([0.0]), np.array([0.0448]))[0] * spec.p0_pa / 98.1 for t in range(len(res["times"]))])
            p_bot_op = np.array([eval_field_on_points_3d(geom, res["q_op"][t], np.array([0.0]), np.array([0.0]), np.array([0.0448]))[0] * spec.p0_pa / 98.1 for t in range(len(res["times"]))])
            p_ff_ex = old_npz[f"{pfx}_p_ff_ex_cm"] if reuse_mode else np.array([eval_field_on_points_3d(geom, res["q_ex"][t], np.array([-0.225]), np.array([0.0]), np.array([0.045]))[0] * spec.p0_pa / 98.1 for t in range(len(res["times"]))])
            p_ff_op = np.array([eval_field_on_points_3d(geom, res["q_op"][t], np.array([-0.225]), np.array([0.0]), np.array([0.045]))[0] * spec.p0_pa / 98.1 for t in range(len(res["times"]))])
            p_bot_mean = np.convolve(p_bot_op, np.ones(w_win) / w_win, mode="valid")
            p_ff_mean = np.convolve(p_ff_op, np.ones(w_win) / w_win, mode="valid")
            sd = sumer_dig["Sumer2006_Test10_Rough_e12p5cm"]
            exp_bot_max = float(sd["curve1_pipe_bot_peak_mean_cm"])
            exp_ff_max = float(sd["curve2_far_field_peak_mean_cm"])
            print(f"  Sumer Test 10 (cm H2O): pipe_bot max_mean={p_bot_mean.max():.2f} cm (end={p_bot_mean[-1]:.2f}), far_field max_mean={p_ff_mean.max():.2f} cm | Exp Curve1(pipe_bot)={exp_bot_max:.2f} cm, Curve2(far_field)={exp_ff_max:.2f} cm, theory p'=8.4 cm", flush=True)
            probes = {"p_bot_ex_cm": p_bot_ex, "p_bot_op_cm": p_bot_op, "p_ff_ex_cm": p_ff_ex, "p_ff_op_cm": p_ff_op}
            probe_metrics = {
                "pipe_bot_max_mean_cm": float(p_bot_mean.max()),
                "pipe_bot_end_mean_cm": float(p_bot_mean[-1]),
                "ff_max_mean_cm": float(p_ff_mean.max()),
                "exp_pipe_bot_peak_mean_cm": exp_bot_max,
                "exp_far_field_peak_mean_cm": exp_ff_max,
                "exp_max_mean_cm": exp_bot_max,
            }
        else:
            depths_mm = [10.0, 40.0, 91.0] if "P5_1" in spec.case_id else [15.0, 45.0, 90.0]
            for dm in depths_mm:
                zp = spec.hs - dm * 0.05
                p_ex_kpa = old_npz[f"{pfx}_z{int(dm)}mm_ex_kpa"] if reuse_mode else np.array([eval_field_on_points_3d(geom, res["q_ex"][t], np.array([0.0]), np.array([0.0]), np.array([zp]))[0] * spec.p0_pa / 1000.0 for t in range(len(res["times"]))])
                p_op_kpa = np.array([eval_field_on_points_3d(geom, res["q_op"][t], np.array([0.0]), np.array([0.0]), np.array([zp]))[0] * spec.p0_pa / 1000.0 for t in range(len(res["times"]))])
                p_mean = np.convolve(p_op_kpa, np.ones(w_win) / w_win, mode="valid")
                probes[f"z{int(dm)}mm_ex_kpa"] = p_ex_kpa
                probes[f"z{int(dm)}mm_op_kpa"] = p_op_kpa
                probe_metrics[f"z{int(dm)}mm_max_mean_kpa"] = float(p_mean.max())
                probe_metrics[f"z{int(dm)}mm_end_mean_kpa"] = float(p_mean[-1])
                print(f"  {spec.case_id} z=-{int(dm)}mm (proto -{dm*0.05:.2f}m, sig0={spec.gamma_sub*dm*0.05/1000:.1f} kPa): max_mean={p_mean.max():.2f} kPa, end_mean={p_mean[-1]:.2f} kPa", flush=True)

        stride_s = max(1, spec.steps_per_wave // 2)  # 2 frames per wave for 3D fields (compact & matches COMSOL snapshots!)
        save_npz[f"{pfx}_x_nodes"] = geom.x_nodes_1d
        save_npz[f"{pfx}_y_nodes"] = geom.y_nodes_1d
        save_npz[f"{pfx}_z_nodes"] = geom.z_nodes_1d
        save_npz[f"{pfx}_times"] = res["times"]
        save_npz[f"{pfx}_times_sub"] = res["times"][::stride_s]
        for karr in ("u_ex", "v_ex", "w_ex", "q_ex"):
            save_npz[f"{pfx}_{karr}"] = old_npz[f"{pfx}_{karr}"] if reuse_mode else res[karr][::stride_s]
        for karr in ("u_op", "v_op", "w_op", "q_op"):
            save_npz[f"{pfx}_{karr}"] = res[karr][::stride_s]
        for pk, pv in probes.items():
            save_npz[f"{pfx}_{pk}"] = pv.astype(np.float32)

        d_spec = dict(spec.__dict__)
        d_spec["m_v"] = spec.m_v
        d_spec["sigma_factor"] = spec.sigma_factor
        d_spec["stride_sub"] = stride_s
        manifest_cases.append(d_spec)
        out_summary[spec.case_id] = {
            "n_steps": spec.n_waves * spec.steps_per_wave,
            "rel_tol": rtol,
            "mean_krylov_iters": round(res["mean_krylov_iters"], 2),
            "op_vs_mpm_q_pct": round(res["op_vs_mpm_q_pct"], 4),
            "op_vs_mpm_disp_pct": round(res["op_vs_mpm_disp_pct"], 4),
            "t_exact_cpu_s": round(res["t_exact_s"], 2),
            "t_zeroshot_gpu_s": round(res["t_op_s"], 2),
            "min_g_exact": round(res["min_g_exact"], 4),
            "min_g_op": round(res["min_g_op"], 4),
            "probes": probe_metrics,
        }
    if old_npz is not None:
        old_npz.close()

    (COMSOL_DIR / "liquefaction_manifest.json").write_text(json.dumps({"cases": manifest_cases}, indent=2), encoding="utf-8")
    np.savez(RES_DIR / "phaseB_liquefaction_mpm_and_zeroshot.npz", **save_npz)
    (RES_DIR / "phaseB_liquefaction_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print("\n=== Phase B (Sumer 2006 Test 10 + Sassa 1999 P5-1 & P4-1) Complete! ===", flush=True)


if __name__ == "__main__":
    main()
