"""Controlled 3D Ablation Study for Krylov-Looped-3D (Freq) & Krylov-DualLoop-3D (Time)
against frozen native COMSOL Multiphysics 6.4 Fine / Refined benchmarks.

Suites:
  1. 3D Frequency Component Ablation on Sun2019_Test10, Trench3D_HardOOD (840x), and Zero-Shot Zhai2018_Fig14c (109.5x)
  2. Test-Time Compute Scaling Curve (K = 1, 2, 4, 8, 12, 16, 20, 28): Krylov-Looped vs 1D-MinRes Looped vs Pure Jacobi-FGMRES
  3. 3D Time-Domain Liquefaction Component Ablation on Sumer2006_Trench3D_Time (574x, 48 BDF2 steps vs COMSOL Fine)
  4. Zero-Shot Extreme Low-Permeability Ablation on Sumer2006_Test10_Exp (k=1e-6 m/s, 14 waves vs COMSOL Refined1):
       w/o Schur Scaling, w/o Float64 MGS2, w/o 1-Step Picard, w/o Neural Precond, vs Full Method.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from looped_mpm.mpm_physics import solve_dispersion
import realistic_3d.train_realistic_3d as tr
from realistic_3d.realistic_mpm_3d import (
    RealisticFlume3DConfig,
    RealisticTimeFlume3DConfig,
    StretchedMPMGeometry3D,
    load_comsol_grid_log10k,
)
from realistic_3d.realistic_time_mpm_3d import (
    BatchedRealisticMPM3D,
    BatchedRealisticTimeMPM3D,
)
from realistic_3d.realistic_models_3d import (
    RealisticAutoregressive3D,
    RealisticDualLoopMPM3D,
    RealisticLoopedMPM3D,
    RealisticSinglePassImp3D,
    RealisticSinglePassUNet3D,
    batched_krylov_freq_3d,
    batched_krylov_time_3d,
    make_warm_start_roller_3d,
    pack_real_4,
    realistic_fgmres_freq_3d,
    realistic_fgmres_time_3d,
    unpack_real_4_roller,
)
from realistic_3d.low_permeability import (
    LiqExpSpec,
    build_liq_geom_and_masks,
)

R3D = ROOT / "realistic_3d"
OUT_DIR = R3D / "results" / "ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rel_l2(a, b) -> float:
    a = np.asarray(a); b = np.asarray(b)
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        a = a.astype(np.complex128); b = b.astype(np.complex128)
    else:
        a = a.astype(np.float64); b = b.astype(np.float64)
    return float(100.0 * np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


class ZeroFiLMLoopedWrapper:
    """Wraps RealisticLoopedMPM3D / RealisticDualLoopMPM3D with zeroed FiLM gates (material/context conditioning ablated)."""
    def __init__(self, model):
        self.model = model
    def encode_material(self, feats):
        gates = self.model.encode_material(feats)
        return tuple((torch.zeros_like(a), torch.zeros_like(b)) for a, b in gates)
    def encode_step_context(self, feats):
        gates = self.model.encode_step_context(feats)
        return tuple((torch.zeros_like(a), torch.zeros_like(b)) for a, b in gates)
    def apply_vcycle(self, x, gates):
        return self.model.apply_vcycle(x, gates)


def build_single_freq_batch(geom: StretchedMPMGeometry3D, case: dict, dev: torch.device):
    """Build GPU batch dict for one frequency-domain case without requiring an exact CPU solve."""
    info = geom.case_masks_and_params(case)
    sh = (geom.nz_n, geom.ny_n, geom.nx_n)
    omega = 2.0 * math.pi / float(case["period"])
    k_ref = 10.0 ** float(info["mean_log10k"])
    cp = geom.cfg.gamma_w * geom.cfg.storage * omega / k_ref
    ce = geom.cfg.gamma_w * omega / (k_ref * geom.cfg.shear_modulus)
    kx, ky = float(case["kx"]), float(case["ky"])

    q_face = np.exp(-1j * (kx * geom.top_face_x + ky * geom.top_face_y))
    fw_top = np.zeros(geom.n_nodes, dtype=np.complex128)
    np.add.at(fw_top, geom.top_face_nodes, -(geom.top_face_w * q_face)[:, None] * geom.top_face_N)
    q_col = info["q_col"]

    return {
        "vol_mp": torch.tensor(info["vol_mp"][None, :], dtype=torch.float32, device=dev),
        "kr_mp": torch.tensor(info["kr_mp"][None, :], dtype=torch.float32, device=dev),
        "pen_conn": torch.tensor(info["pen_conn"][None, :, :], dtype=torch.long, device=dev),
        "pen_N": torch.tensor(info["pen_N"][None, :, :], dtype=torch.float32, device=dev),
        "pen_w": torch.tensor(info["pen_w"][None, :], dtype=torch.float32, device=dev),
        "mp_num": torch.tensor([cp], dtype=torch.float32, device=dev),
        "me_num": torch.tensor([ce], dtype=torch.float32, device=dev),
        "kx": torch.tensor([kx], dtype=torch.float32, device=dev),
        "ky": torch.tensor([ky], dtype=torch.float32, device=dev),
        "xc": torch.tensor([float(case["xc"])], dtype=torch.float32, device=dev),
        "zc": torch.tensor([float(case["zc"])], dtype=torch.float32, device=dev),
        "u_free": torch.tensor(info["u_free"].reshape(sh)[None], device=dev),
        "v_free": torch.tensor(info["v_free"].reshape(sh)[None], device=dev),
        "w_free": torch.tensor(info["w_free"].reshape(sh)[None], device=dev),
        "flu_free": torch.tensor(info["flu_free"].reshape(sh)[None], device=dev),
        "active_node": torch.tensor(info["active_node"].reshape(sh)[None], device=dev),
        "nodal_vol": torch.tensor(info["nodal_vol"].reshape(sh)[None], dtype=torch.float32, device=dev),
        "fw_top": torch.tensor(fw_top.reshape(sh)[None], dtype=torch.complex64, device=dev),
        "q_col": torch.tensor(q_col.reshape(sh)[None], dtype=torch.complex64, device=dev),
    }


@torch.no_grad()
def eval_freq_variant(geom, eval_grid, variant_fn, fine_u, fine_v, fine_w, fine_q, mask, project_to_eg: bool):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    u, v, w, q = variant_fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ua = u[0].cpu().numpy(); va = v[0].cpu().numpy(); wa = w[0].cpu().numpy(); qa = q[0].cpu().numpy()
    if project_to_eg:
        ua = tr.project_field_to_eval_grid(geom, ua, eval_grid)
        va = tr.project_field_to_eval_grid(geom, va, eval_grid)
        wa = tr.project_field_to_eval_grid(geom, wa, eval_grid)
        qa = tr.project_field_to_eval_grid(geom, qa, eval_grid)
    eq = rel_l2(qa[mask], fine_q[mask])
    ed = rel_l2(
        np.stack([ua[mask], va[mask], wa[mask]], axis=0),
        np.stack([fine_u[mask], fine_v[mask], fine_w[mask]], axis=0),
    )
    return {"q_pct": round(eq, 3), "disp_pct": round(ed, 3), "gpu_s": round(dt, 4)}


@torch.no_grad()
def run_sumer_exp_ablation(
    spec: LiqExpSpec,
    dl_model: RealisticDualLoopMPM3D,
    dev: torch.device,
    use_neural: bool = True,
    use_schur: bool = True,
    use_f64_cgs2: bool = True,
    use_restart_cgs2: bool = True,
    use_picard: bool = True,
    two_pass_cgs: bool = True,
    m_inner: int = 72,
    max_restarts: int = 2,
    rel_tol: float = 4.0e-4,
):
    """Strict single-variable controlled ablation on Zero-Shot Sumer2006_Test10_Exp (k=1e-6 m/s, 14 waves)."""
    tcfg, geom, info = build_liq_geom_and_masks(spec)
    tmpm = BatchedRealisticTimeMPM3D(geom, tcfg, dev)
    sh = (geom.nz_n, geom.ny_n, geom.nx_n)
    dt = spec.period / spec.steps_per_wave
    n_steps = spec.n_waves * spec.steps_per_wave
    cp_b = spec.gamma_w * spec.storage / (dt * spec.k_soil)
    ce_b = spec.gamma_w / (dt * spec.k_soil * spec.G0)
    mv_G0 = spec.m_v * spec.G0
    sig0 = np.maximum(spec.gamma_sub * spec.sigma_factor * (spec.hs - geom.mp_z), spec.sigma_floor)
    cb = {
        "vol_mp": torch.tensor(info["vol_mp"][None, :], dtype=torch.float32, device=dev),
        "kr_mp": torch.tensor(info["kr_mp"][None, :], dtype=torch.float32, device=dev),
        "pen_conn": torch.tensor(info["pen_conn"][None, :, :], dtype=torch.long, device=dev),
        "pen_N": torch.tensor(info["pen_N"][None, :, :], dtype=torch.float32, device=dev),
        "pen_w": torch.tensor(info["pen_w"][None, :], dtype=torch.float32, device=dev),
        "cp_num": torch.tensor([cp_b], dtype=torch.float32, device=dev),
        "ce_num": torch.tensor([ce_b], dtype=torch.float32, device=dev),
        "p0_pa": torch.tensor([spec.p0_pa], dtype=torch.float32, device=dev),
        "period": torch.tensor([spec.period], dtype=torch.float32, device=dev),
        "u_free": torch.tensor(info["u_free"].reshape(sh)[None], device=dev),
        "v_free": torch.tensor(info["v_free"].reshape(sh)[None], device=dev),
        "w_free": torch.tensor(info["w_free"].reshape(sh)[None], device=dev),
        "flu_free": torch.tensor(info["flu_free"].reshape(sh)[None], device=dev),
        "active_node": torch.tensor(info["active_node"].reshape(sh)[None], device=dev),
        "nodal_vol": torch.tensor(info["nodal_vol"].reshape(sh)[None], dtype=torch.float32, device=dev),
    }
    sig0_t = torch.tensor(sig0[None, :], dtype=torch.float32, device=dev)
    omega = 2.0 * math.pi / spec.period

    u = torch.zeros((1,) + sh, device=dev); v = u.clone(); w = u.clone(); q = u.clone()
    up, vp, wp, qp = u.clone(), v.clone(), w.clone(), q.clone()
    qpp = torch.zeros((1, geom.n_mp), device=dev); evp = qpp.clone(); qpc = qpp.clone(); evc = qpp.clone()
    ru = qpp.clone(); g = torch.ones_like(qpp); rr1 = qpp.clone(); rr2 = qpp.clone()

    stride = max(1, spec.steps_per_wave // 2)
    uh, vh, wh, qh = [u[0].cpu().numpy()], [v[0].cpu().numpy()], [w[0].cpu().numpy()], [q[0].cpu().numpy()]
    orth_dtype = torch.float64 if use_f64_cgs2 else torch.float32

    def solve_step(u0, v0, w0, q0, fw_t, bq_t, qd_t, g_use, a_bdf):
        pre = tmpm.precompute_step(cb, g_use, a_bdf=a_bdf)
        if not use_restart_cgs2:
            if use_schur:
                pre["dp"] = pre["dp"] + a_bdf * cb["ce_num"].view(-1, 1, 1, 1) * mv_G0 * cb["nodal_vol"]
            u_o, v_o, w_o, q_o = batched_krylov_time_3d(
                tmpm, u0, v0, w0, q0, fw_t, bq_t, qd_t, g_use, cb, dl_model, pre=pre, steps=28, a_bdf=a_bdf
            )
            return u_o, v_o, w_o, q_o, 28

        pre_eff = dict(pre)
        if use_schur:
            pre_eff["dp"] = pre["dp"] + a_bdf * cb["ce_num"].view(-1, 1, 1, 1) * mv_G0 * cb["nodal_vol"]
        gates = dl_model.encode_step_context(pre_eff["step_feats"]) if use_neural else None
        z_z = torch.zeros_like(u0)
        q_d_only = torch.where(tmpm.is_top.unsqueeze(0), qd_t, z_z)
        r_ref = pack_real_4(*tmpm.preconditioned_residual(z_z, z_z, z_z, q_d_only, fw_t, bq_t, g_use, cb, pre_eff))
        b_norm = max(float(r_ref.to(orth_dtype).norm().item()), 1e-20)

        us, vs, ws, qs = make_warm_start_roller_3d(u0, v0, w0, q0, qd_t, cb, tmpm.is_top)
        r4 = pack_real_4(*tmpm.preconditioned_residual(us, vs, ws, qs, fw_t, bq_t, g_use, cb, pre_eff))
        if float(r4.to(orth_dtype).norm().item()) / b_norm <= rel_tol:
            return us, vs, ws, qs, 0
        N = r4.numel()
        tot = 0
        for cyc in range(max_restarts):
            if cyc > 0:
                r4 = pack_real_4(*tmpm.preconditioned_residual(us, vs, ws, qs, fw_t, bq_t, g_use, cb, pre_eff))
            vc = r4.reshape(-1).to(orth_dtype)
            beta = float(vc.norm().item())
            if beta / b_norm <= rel_tol or beta < 1e-20:
                break
            V = torch.empty((m_inner + 1, N), dtype=orth_dtype, device=dev)
            V[0] = vc / beta
            Z = []
            H = torch.zeros((m_inner + 1, m_inner), dtype=torch.float64, device=dev)
            m_act = 0
            for j in range(m_inner):
                tot += 1; m_act = j + 1
                vj4 = V[j].to(torch.float32).view_as(r4)
                if use_neural:
                    rms = vj4.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
                    z4 = rms * dl_model.apply_vcycle(vj4 / rms.clamp_min(1e-20), gates)
                else:
                    z4 = vj4
                zu, zv, zw, zq = unpack_real_4_roller(z4, cb)
                Z.append((zu, zv, zw, zq))
                azu, azv, azw, azq = tmpm.apply_operator(zu, zv, zw, zq, g_use, cb, a_bdf=a_bdf)
                z0 = torch.zeros_like(azu)
                wv = pack_real_4(
                    torch.where(cb["u_free"], azu / pre_eff["du"], z0),
                    torch.where(cb["v_free"], azv / pre_eff["dv"], z0),
                    torch.where(cb["w_free"], azw / pre_eff["dw"], z0),
                    torch.where(cb["flu_free"], azq / pre_eff["dp"], z0),
                ).reshape(-1).to(orth_dtype)
                # Classical Gram-Schmidt (1-pass CGS or 2-pass CGS2) in orth_dtype (FP64 or FP32)
                Vj = V[: j + 1]
                h1 = torch.mv(Vj, wv); wv = wv - torch.mv(Vj.T, h1)
                if two_pass_cgs:
                    h2 = torch.mv(Vj, wv); wv = wv - torch.mv(Vj.T, h2)
                    H[: j + 1, j] = (h1 + h2).to(torch.float64)
                else:
                    H[: j + 1, j] = h1.to(torch.float64)
                hn = float(wv.norm().item()); H[j + 1, j] = hn
                if hn < 1e-13 * max(beta, 1.0):
                    break
                V[j + 1] = wv / hn
                if (j + 1) % 4 == 0 or j == m_inner - 1:
                    H_np = H[: j + 2, : j + 1].cpu().numpy()
                    e1 = np.zeros(j + 2); e1[0] = beta
                    y, _, _, _ = np.linalg.lstsq(H_np, e1, rcond=1e-12)
                    if float(np.linalg.norm(e1 - H_np @ y)) / b_norm <= rel_tol:
                        break
            H_np = H[: m_act + 1, :m_act].cpu().numpy()
            e1 = np.zeros(m_act + 1); e1[0] = beta
            y, _, _, _ = np.linalg.lstsq(H_np, e1, rcond=1e-12)
            for j in range(m_act):
                yj = float(y[j])
                us = us + yj * Z[j][0]; vs = vs + yj * Z[j][1]; ws = ws + yj * Z[j][2]; qs = qs + yj * Z[j][3]
            if float(np.linalg.norm(e1 - H_np @ y)) / b_norm <= rel_tol:
                break
        return us, vs, ws, qs, tot

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = []
    diverged = False
    for step in range(n_steps):
        tn = (step + 1) * dt
        a_bdf = 1.0 if step == 0 else 1.5
        ramp = 0.5 * (1.0 - math.cos(math.pi * min(1.0, tn / (spec.ramp_waves * spec.period))))
        qf = ramp * np.sin(omega * tn - spec.kw * geom.top_face_x)
        fw = np.zeros(geom.n_nodes); np.add.at(fw, geom.top_face_nodes, -(geom.top_face_w * qf)[:, None] * geom.top_face_N)
        qd = np.zeros(geom.n_nodes); qd[geom.is_top] = ramp * np.sin(omega * tn - spec.kw * geom.node_xyz[geom.is_top, 0])
        fw_t = torch.tensor(fw.reshape(sh)[None], dtype=torch.float32, device=dev)
        qd_t = torch.tensor(qd.reshape(sh)[None], dtype=torch.float32, device=dev)

        uws = 2.0 * u - up if step >= 1 else u; vws = 2.0 * v - vp if step >= 1 else v
        wws = 2.0 * w - wp if step >= 1 else w; qws = 2.0 * q - qp if step >= 1 else q
        up, vp, wp, qp = u, v, w, q

        n_pic = 2 if use_picard else 1
        rr_use = (2.0 * rr1 - rr2).clamp_min(0.0) if (not use_picard and step >= 1) else rr1
        g_use = g; ru_prev = ru
        us, vs, ws, qs = uws, vws, wws, qws
        sit = 0
        for _ in range(n_pic):
            qsrc = ce_b * spec.q_gain * (mv_G0 / g_use) * (sig0_t / spec.p0_pa) * (rr_use * dt)
            rm = cb["vol_mp"] * (cp_b * (2.0 * qpc - 0.5 * qpp) + ce_b * (2.0 * evc - 0.5 * evp) + qsrc) if step >= 1 else cb["vol_mp"] * (cp_b * qpc + ce_b * evc + qsrc)
            bq_t = tmpm._p2g(rm, tmpm.N).view(1, *sh)
            us, vs, ws, qs, nit = solve_step(us, vs, ws, qs, fw_t, bq_t, qd_t, g_use, a_bdf)
            sit += nit
            qn, evn, tau = tmpm.gather_particle_q_ev_tau(us, vs, ws, qs, g_use)
            csr = (spec.p0_pa * tau) / sig0_t
            exc = (csr - spec.csr_th).clamp_min(0.0); exc2 = exc.square()
            rrn = torch.where(cb["vol_mp"] > 0.0, (spec.c_rate / spec.period) * (exc2 / (spec.c_half + exc2)) * (spec.ru_max - ru_prev).clamp_min(0.0), torch.zeros_like(ru_prev))
            run = (ru_prev + 0.5 * (rr1 + rrn) * dt).clamp(0.0, spec.ru_max)
            gn = 1.0 - spec.alpha_soft * run
            rr_use = rrn; g_use = gn
        iters.append(sit)
        u, v, w, q = us, vs, ws, qs
        qpp, evp = qpc, evc; qpc, evc = qn, evn
        ru = run; g = gn; rr2, rr1 = rr1, rrn
        if not torch.isfinite(q).all() or float(q.abs().max().item()) > 1e3:
            diverged = True
            break
        if (step + 1) % stride == 0:
            uh.append(u[0].cpu().numpy()); vh.append(v[0].cpu().numpy()); wh.append(w[0].cpu().numpy()); qh.append(q[0].cpu().numpy())
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    if diverged:
        return {"diverged": True, "diverged_step": step + 1, "gpu_s": round(wall, 2), "avg_k": round(float(np.mean(iters)), 1)}
    return {
        "diverged": False, "gpu_s": round(wall, 2), "avg_k": round(float(np.mean(iters)), 1),
        "u": np.stack(uh), "v": np.stack(vh), "w": np.stack(wh), "q": np.stack(qh),
    }


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(R3D / "results" / "realistic_3d_checkpoints.pt", map_location=dev, weights_only=True)

    fcfg = RealisticFlume3DConfig(**ckpt["fcfg"])
    tcfg = RealisticTimeFlume3DConfig(**ckpt["tcfg"])
    geom_f = StretchedMPMGeometry3D(fcfg)
    geom_t = StretchedMPMGeometry3D(tcfg)
    mpm_f = BatchedRealisticMPM3D(geom_f, dev)
    tmpm_t = BatchedRealisticTimeMPM3D(geom_t, tcfg, dev)

    sp4_f = RealisticSinglePassUNet3D(base=22).to(dev); sp4_f.load_state_dict(ckpt["sp4_f"]); sp4_f.eval()
    looped_f = RealisticLoopedMPM3D(base=16).to(dev); looped_f.load_state_dict(ckpt["looped_f"]); looped_f.eval()
    ar_t = RealisticAutoregressive3D(base=14).to(dev); ar_t.load_state_dict(ckpt["ar_t"]); ar_t.eval()
    sp4_t = RealisticSinglePassImp3D(base=22).to(dev); sp4_t.load_state_dict(ckpt["sp4_t"]); sp4_t.eval()
    dl_t = RealisticDualLoopMPM3D(base=16).to(dev); dl_t.load_state_dict(ckpt["dl_t"]); dl_t.eval()

    com_v2 = np.load(R3D / "comsol_verification" / "comsol_results.npz")
    eg_npz = np.load(R3D / "comsol_verification" / "eval_grid.npz")
    eval_grid = {k: eg_npz[k] for k in eg_npz.files}
    man_v2 = json.loads((R3D / "comsol_verification" / "cases_manifest.json").read_text(encoding="utf-8"))
    cases_v2 = {c["case_id"]: c for c in man_v2["cases"]}

    zz_eg, yy_eg, xx_eg = np.meshgrid(eval_grid["z_nodes"], eval_grid["y_nodes"], eval_grid["x_nodes"], indexing="ij")
    def eg_mask(cmeta):
        return ((xx_eg - cmeta["xc"]) ** 2 + (zz_eg - cmeta["zc"]) ** 2) >= (cmeta["pipe_radius"] ** 2)

    # Zero-Shot Zhai2018_Fig14c (109.5x trench, D=8 cm, Lx=2.0 m)
    lit_com = np.load(R3D / "literature_benchmarks" / "comsol_verification" / "comsol_lit_results.npz")
    zhai_man = json.loads((R3D / "literature_benchmarks" / "comsol_verification" / "zhai2018_manifest.json").read_text(encoding="utf-8"))
    zc_dict = [c for c in zhai_man["cases"] if c["case_id"] == "Zhai2018_Fig14c_d050_D8"][0]
    fcfg_zhai = RealisticFlume3DConfig(
        lx=zc_dict["lx"], ly=zc_dict["ly"], hs=zc_dict["hs"], water_depth=zc_dict["water_depth_m"],
        pipe_radius=zc_dict["pipe_radius"], nx_node=40, ny_node=12, nz_node=20,
        alpha_x=2.90, alpha_z=1.45, shear_modulus=zc_dict["G0_pa"], poisson=zc_dict["nu"],
        gamma_w=zc_dict["gamma_w"], storage=zc_dict["storage_pa_inv"],
    )
    geom_zhai = StretchedMPMGeometry3D(fcfg_zhai)
    mpm_zhai = BatchedRealisticMPM3D(geom_zhai, dev)
    gxs, gys, gzs, gvals = load_comsol_grid_log10k(str(R3D / "literature_benchmarks" / "comsol_verification" / zc_dict["log10k_grid_file"]))
    case_zhai = {
        "log10k": gvals.astype(np.float32), "log10k_grid": (gxs, gys, gzs, gvals),
        "period": zc_dict["period_s"], "water_depth": zc_dict["water_depth_m"],
        "wave_height": zc_dict["wave_height_m"], "p0_pa": zc_dict["p0_pa"], "xc": zc_dict["xc"], "zc": zc_dict["zc"],
        "kw": zc_dict["kw"], "kx": zc_dict["kx"], "ky": zc_dict["ky"],
    }

    # =========================================================================
    # SUITE 1: 3D FREQUENCY COMPONENT ABLATION
    # =========================================================================
    print("=== SUITE 1: 3D Frequency Component Ablation (vs Native COMSOL 6.4 Fine) ===", flush=True)
    sun_meta = cases_v2["Sun2019_Test10"]
    ood_meta = cases_v2["Trench3D_HardOOD_Oblique"]
    freq_targets = [
        ("Sun2019_Test10", mpm_f, geom_f, tr.load_comsol_benchmark_case(sun_meta), True,
         com_v2["sun_fine_u"], com_v2["sun_fine_v"], com_v2["sun_fine_w"], com_v2["sun_fine_q"], eg_mask(sun_meta)),
        ("Trench3D_HardOOD_840x", mpm_f, geom_f, tr.load_comsol_benchmark_case(ood_meta), True,
         com_v2["ood_fine_u"], com_v2["ood_fine_v"], com_v2["ood_fine_w"], com_v2["ood_fine_q"], eg_mask(ood_meta)),
        ("Zhai2018_Fig14c_109x_ZeroShot", mpm_zhai, geom_zhai, case_zhai, False,
         lit_com["Zhai2018_Fig14c_d050_D8_fine_u"], lit_com["Zhai2018_Fig14c_d050_D8_fine_v"],
         lit_com["Zhai2018_Fig14c_d050_D8_fine_w"], lit_com["Zhai2018_Fig14c_d050_D8_fine_q"],
         lit_com["Zhai2018_Fig14c_d050_D8_active_mask"]),
    ]

    freq_ablation = {}
    no_film_f = ZeroFiLMLoopedWrapper(looped_f)
    for cname, mpm_c, geom_c, cdict, proj_eg, fu, fv, fw, fq, mask in freq_targets:
        batch = build_single_freq_batch(geom_c, cdict, dev)
        pre = mpm_c.precompute_batch(batch)
        _ = batched_krylov_freq_3d(mpm_c, batch, pre, looped_f, steps=4)  # warmup
        res = {}
        res["SinglePass-3D-4x (784k, K=1)"] = eval_freq_variant(geom_c, eval_grid, lambda: sp4_f(mpm_c, batch, pre, steps=1)[-1], fu, fv, fw, fq, mask, proj_eg)
        res["w/o Neural Precond (Jacobi-FGMRES K=20)"] = eval_freq_variant(geom_c, eval_grid, lambda: realistic_fgmres_freq_3d(mpm_c, batch, neural_precond=None, max_iter=20, rel_tol=0.0)[0], fu, fv, fw, fq, mask, proj_eg)
        res["w/o Krylov & MinRes (Fixed-Step Looped K=20)"] = eval_freq_variant(geom_c, eval_grid, lambda: looped_f(mpm_c, batch, pre, steps=20, use_minres_step=False)[-1], fu, fv, fw, fq, mask, proj_eg)
        res["w/o Krylov (1D-MinRes Looped K=20)"] = eval_freq_variant(geom_c, eval_grid, lambda: looped_f(mpm_c, batch, pre, steps=20, use_minres_step=True)[-1], fu, fv, fw, fq, mask, proj_eg)
        res["w/o Material FiLM (Krylov-Looped K=20)"] = eval_freq_variant(geom_c, eval_grid, lambda: batched_krylov_freq_3d(mpm_c, batch, pre, no_film_f, steps=20), fu, fv, fw, fq, mask, proj_eg)
        res["Full Krylov-Looped-3D (K=20, 585k)"] = eval_freq_variant(geom_c, eval_grid, lambda: batched_krylov_freq_3d(mpm_c, batch, pre, looped_f, steps=20), fu, fv, fw, fq, mask, proj_eg)
        res["Full Krylov-Looped-3D (K=28, 585k)"] = eval_freq_variant(geom_c, eval_grid, lambda: batched_krylov_freq_3d(mpm_c, batch, pre, looped_f, steps=28), fu, fv, fw, fq, mask, proj_eg)
        freq_ablation[cname] = res
        print(f"\n[{cname}]", flush=True)
        for k, v in res.items():
            print(f"  {k:46s}: q={v['q_pct']:6.2f}% | disp={v['disp_pct']:6.2f}% | {v['gpu_s']*1000:5.1f} ms", flush=True)

    # =========================================================================
    # SUITE 2: TEST-TIME COMPUTE SCALING CURVES (K = 1..28)
    # =========================================================================
    print("\n=== SUITE 2: Test-Time Compute Scaling (K=1..28) ===", flush=True)
    k_grid = [1, 2, 4, 8, 12, 16, 20, 28]
    scaling = {}
    for cname, mpm_c, geom_c, cdict, proj_eg, fu, fv, fw, fq, mask in freq_targets[1:]:
        batch = build_single_freq_batch(geom_c, cdict, dev)
        pre = mpm_c.precompute_batch(batch)
        scaling[cname] = {"K": k_grid, "krylov_q": [], "krylov_d": [], "minres_q": [], "minres_d": [], "jacobi_q": [], "jacobi_d": []}
        for K in k_grid:
            rk = eval_freq_variant(geom_c, eval_grid, lambda K=K: batched_krylov_freq_3d(mpm_c, batch, pre, looped_f, steps=K), fu, fv, fw, fq, mask, proj_eg)
            rm = eval_freq_variant(geom_c, eval_grid, lambda K=K: looped_f(mpm_c, batch, pre, steps=K, use_minres_step=True)[-1], fu, fv, fw, fq, mask, proj_eg)
            rj = eval_freq_variant(geom_c, eval_grid, lambda K=K: realistic_fgmres_freq_3d(mpm_c, batch, neural_precond=None, max_iter=K, rel_tol=0.0)[0], fu, fv, fw, fq, mask, proj_eg)
            scaling[cname]["krylov_q"].append(rk["q_pct"]); scaling[cname]["krylov_d"].append(rk["disp_pct"])
            scaling[cname]["minres_q"].append(rm["q_pct"]); scaling[cname]["minres_d"].append(rm["disp_pct"])
            scaling[cname]["jacobi_q"].append(rj["q_pct"]); scaling[cname]["jacobi_d"].append(rj["disp_pct"])
        print(f"  {cname} K=28: Krylov q={scaling[cname]['krylov_q'][-1]:.2f}% | MinRes q={scaling[cname]['minres_q'][-1]:.2f}% | Jacobi q={scaling[cname]['jacobi_q'][-1]:.2f}%", flush=True)

    # =========================================================================
    # SUITE 3: 3D TIME-DOMAIN LIQUEFACTION ABLATION (Sumer2006_Trench3D_Time 574x, 48 steps vs COMSOL Fine)
    # =========================================================================
    print("\n=== SUITE 3: 3D Time-Domain Liquefaction Ablation (Sumer2006_Trench3D_Time, 48 steps vs COMSOL Fine) ===", flush=True)
    time_meta = cases_v2["Sumer2006_Trench3D_Time"]
    case_t = tr.load_comsol_benchmark_case(time_meta)
    # Build single-case time split directly (no slow exact CPU solve needed!)
    from realistic_3d.realistic_time_mpm_3d import mudline_wave_time_realistic_3d
    info_t = geom_t.case_masks_and_params(case_t)
    sh_t = (geom_t.nz_n, geom_t.ny_n, geom_t.nx_n)
    n_t = 48
    period_t = float(case_t["period"]); omega_t = 2.0 * math.pi / period_t
    dt_t = period_t / tcfg.steps_per_wave
    k_ref_t = 10.0 ** float(info_t["mean_log10k"])
    fw_hist_t = np.zeros((1, n_t) + sh_t, dtype=np.float32)
    qd_hist_t = np.zeros((1, n_t) + sh_t, dtype=np.float32)
    for s in range(n_t):
        fws, qds = mudline_wave_time_realistic_3d(geom_t, float(case_t["kx"]), float(case_t["ky"]), omega_t, period_t, (s + 1) * dt_t)
        fw_hist_t[0, s] = fws.reshape(sh_t); qd_hist_t[0, s] = qds.reshape(sh_t)
    cb_t = {
        "vol_mp": torch.tensor(info_t["vol_mp"][None, :], dtype=torch.float32, device=dev),
        "kr_mp": torch.tensor(info_t["kr_mp"][None, :], dtype=torch.float32, device=dev),
        "pen_conn": torch.tensor(info_t["pen_conn"][None, :, :], dtype=torch.long, device=dev),
        "pen_N": torch.tensor(info_t["pen_N"][None, :, :], dtype=torch.float32, device=dev),
        "pen_w": torch.tensor(info_t["pen_w"][None, :], dtype=torch.float32, device=dev),
        "cp_num": torch.tensor([tcfg.gamma_w * tcfg.storage / (dt_t * k_ref_t)], dtype=torch.float32, device=dev),
        "ce_num": torch.tensor([tcfg.gamma_w / (dt_t * k_ref_t * tcfg.shear_modulus)], dtype=torch.float32, device=dev),
        "p0_pa": torch.tensor([float(case_t["p0_pa"])], dtype=torch.float32, device=dev),
        "period": torch.tensor([period_t], dtype=torch.float32, device=dev),
        "u_free": torch.tensor(info_t["u_free"].reshape(sh_t)[None], device=dev),
        "v_free": torch.tensor(info_t["v_free"].reshape(sh_t)[None], device=dev),
        "w_free": torch.tensor(info_t["w_free"].reshape(sh_t)[None], device=dev),
        "flu_free": torch.tensor(info_t["flu_free"].reshape(sh_t)[None], device=dev),
        "active_node": torch.tensor(info_t["active_node"].reshape(sh_t)[None], device=dev),
        "nodal_vol": torch.tensor(info_t["nodal_vol"].reshape(sh_t)[None], dtype=torch.float32, device=dev),
    }
    fw_t_dev = torch.tensor(fw_hist_t, device=dev)
    qd_t_dev = torch.tensor(qd_hist_t, device=dev)
    mask_t = eg_mask(time_meta)
    fu_t = com_v2["time_fine_u_hist"]; fv_t = com_v2["time_fine_v_hist"]; fw_t_ref = com_v2["time_fine_w_hist"]; fq_t = com_v2["time_fine_q_hist"]
    no_film_t = ZeroFiLMLoopedWrapper(dl_t)

    @torch.no_grad()
    def rollout_t(mode: str, K: int = 16):
        u = torch.zeros((1,) + sh_t, device=dev); v = u.clone(); w = u.clone(); q = u.clone()
        qpp = torch.zeros((1, geom_t.n_mp), device=dev); evp = qpp.clone()
        qpc = qpp.clone(); evc = qpp.clone(); ru = qpp.clone(); g = torch.ones_like(qpp)
        rr1 = qpp.clone(); rr2 = qpp.clone()
        s_pre = tmpm_t.precompute_step(cb_t, g, a_bdf=1.5) if mode == "ar" else None
        up, vp, wp, qp = [u], [v], [w], [q]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for s in range(n_t):
            fws, qds = fw_t_dev[:, s], qd_t_dev[:, s]
            a_bdf = 1.0 if s == 0 else 1.5
            if mode == "ar":
                u, v, w, q = ar_t.step_predict(tmpm_t, u, v, w, q, fws, qds, s_pre, cb_t)
            else:
                bq = tmpm_t.assemble_bdf2_rhs_from_particles(qpc, evc, qpp, evp, rr1, rr2, s, cb_t)
                pre = tmpm_t.precompute_step(cb_t, g, a_bdf=a_bdf)
                if mode == "sp4":
                    u, v, w, q = sp4_t.solve_step(tmpm_t, u, v, w, q, fws, bq, qds, g, cb_t, pre=pre, a_bdf=a_bdf)[-1]
                elif mode == "jacobi":
                    (u, v, w, q), _ = realistic_fgmres_time_3d(tmpm_t, u, v, w, q, fws, bq, qds, g, cb_t, neural_precond=None, max_iter=K, rel_tol=0.0, a_bdf=a_bdf)
                elif mode == "minres":
                    u, v, w, q = dl_t.solve_step(tmpm_t, u, v, w, q, fws, bq, qds, g, cb_t, pre=pre, steps=K, use_minres_step=True, a_bdf=a_bdf)[-1]
                elif mode == "nofilm":
                    u, v, w, q = batched_krylov_time_3d(tmpm_t, u, v, w, q, fws, bq, qds, g, cb_t, no_film_t, pre=pre, steps=K, a_bdf=a_bdf)
                elif mode == "krylov":
                    u, v, w, q = batched_krylov_time_3d(tmpm_t, u, v, w, q, fws, bq, qds, g, cb_t, dl_t, pre=pre, steps=K, a_bdf=a_bdf)
            qpp, evp = qpc, evc
            qpc, evc, ru, g, rr_next = tmpm_t.advance_liquefaction_trapezoidal(u, v, w, q, ru, g, rr1, cb_t)
            rr2, rr1 = rr1, rr_next
            up.append(u); vp.append(v); wp.append(w); qp.append(q)
        torch.cuda.synchronize(); dt_w = time.perf_counter() - t0
        stride = max(1, tcfg.steps_per_wave // 8)
        ua = tr.project_time_to_eval_grid(geom_t, torch.stack(up, 1)[0, ::stride].cpu().numpy(), eval_grid)
        va = tr.project_time_to_eval_grid(geom_t, torch.stack(vp, 1)[0, ::stride].cpu().numpy(), eval_grid)
        wa = tr.project_time_to_eval_grid(geom_t, torch.stack(wp, 1)[0, ::stride].cpu().numpy(), eval_grid)
        qa = tr.project_time_to_eval_grid(geom_t, torch.stack(qp, 1)[0, ::stride].cpu().numpy(), eval_grid)
        eq = rel_l2(qa[1:, mask_t], fq_t[1:, mask_t])
        ed = rel_l2(
            np.stack([ua[1:, mask_t], va[1:, mask_t], wa[1:, mask_t]], axis=1),
            np.stack([fu_t[1:, mask_t], fv_t[1:, mask_t], fw_t_ref[1:, mask_t]], axis=1),
        )
        return {"q_pct": round(eq, 3), "disp_pct": round(ed, 3), "gpu_s": round(dt_w, 3)}

    time_ablation = {}
    for label, mode, K in [
        ("Autoregressive-3D-1x (320k, no physics)", "ar", 1),
        ("SinglePass-Imp-3D-4x (783k, K=1)", "sp4", 1),
        ("w/o Neural Precond (Jacobi-FGMRES K=16)", "jacobi", 16),
        ("w/o Krylov (DualLoop 1D-MinRes K=16)", "minres", 16),
        ("w/o Context FiLM (Krylov-DualLoop K=16)", "nofilm", 16),
        ("Krylov-DualLoop-3D (K=8, 583k)", "krylov", 8),
        ("Krylov-DualLoop-3D (K=12, 583k)", "krylov", 12),
        ("Full Krylov-DualLoop-3D (K=16, 583k)", "krylov", 16),
    ]:
        r = rollout_t(mode, K)
        time_ablation[label] = r
        print(f"  {label:44s}: q={r['q_pct']:6.2f}% | disp={r['disp_pct']:6.2f}% | {r['gpu_s']:5.2f} s", flush=True)

    # =========================================================================
    # SUITE 4: ZERO-SHOT EXTREME LOW-PERMEABILITY ABLATION (Sumer2006 Test 10, k=1e-6 vs COMSOL Refined1)
    # =========================================================================
    print("\n=== SUITE 4: Zero-Shot Extreme Low-Perm Ablation (Sumer2006 Test 10, k=1e-6 m/s vs COMSOL Refined1) ===", flush=True)
    kw_s = solve_dispersion(2.0 * math.pi / 1.60, 0.42)
    p0_s = 9810.0 * 0.166 / (2.0 * math.cosh(kw_s * 0.42))
    spec_su = LiqExpSpec(
        case_id="Sumer2006_Test10_Exp", lx=0.90, ly=0.60, hs=0.17, water_depth=0.42, period=1.60, p0_pa=p0_s, kw=kw_s,
        k_soil=1.0e-6, G0=1.92e6, nu=0.29, storage=1.0e-8, gamma_w=9810.0,
        gamma_sub=10730.0, k0_lat=0.41, sigma_floor=100.0,
        has_pipe=True, pipe_radius=0.04, xc=0.0, zc=0.085,
        c_rate=0.58, csr_th=0.02, c_half=0.025, ru_max=0.98, alpha_soft=0.40,
        beta_fb=0.0, q_gain=1.35, steps_per_wave=16, n_waves=14, ramp_waves=1.5,
        nx_node=40, ny_node=12, nz_node=20, alpha_x=2.60, alpha_z=1.35,
    )
    act_su = lit_com["Sumer2006_Test10_Exp_active_mask"]
    qc_su = lit_com["Sumer2006_Test10_Exp_refined1_q"]
    uc_su = np.stack([lit_com["Sumer2006_Test10_Exp_refined1_u"], lit_com["Sumer2006_Test10_Exp_refined1_v"], lit_com["Sumer2006_Test10_Exp_refined1_w"]], axis=1)

    zeroshot_ablation = {}
    for lbl, kw in [
        ("Small Budget (fixed 1-pass fp32 K=28)", dict(use_neural=True, use_schur=True, use_f64_cgs2=False, use_restart_cgs2=False, use_picard=True)),
        ("w/o Schur Scaling (same 72x2 budget)", dict(use_neural=True, use_schur=False, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=True, m_inner=72, max_restarts=2, rel_tol=4.0e-4)),
        ("w/o Neural Precond (Jacobi, same 72x2)", dict(use_neural=False, use_schur=True, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=True, m_inner=72, max_restarts=2, rel_tol=4.0e-4)),
        ("w/o 1-Step Picard (AB2 extrap, same 72x2)", dict(use_neural=True, use_schur=True, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=False, m_inner=72, max_restarts=2, rel_tol=4.0e-4)),
        ("w/o Restart (1-pass 144x1, same 144 cap)", dict(use_neural=True, use_schur=True, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=True, m_inner=144, max_restarts=1, rel_tol=4.0e-4)),
        ("1-Pass CGS only (same 72x2, no 2nd orth)", dict(use_neural=True, use_schur=True, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=True, two_pass_cgs=False, m_inner=72, max_restarts=2, rel_tol=4.0e-4)),
        ("FP32 CGS2 only (same 72x2, FP64 H-solve)", dict(use_neural=True, use_schur=True, use_f64_cgs2=False, use_restart_cgs2=True, use_picard=True, m_inner=72, max_restarts=2, rel_tol=4.0e-4)),
        ("Full Zero-Shot (NN + Schur + F64-CGS2 + Picard, 4e-4)", dict(use_neural=True, use_schur=True, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=True, m_inner=72, max_restarts=2, rel_tol=4.0e-4)),
        ("Full Zero-Shot Tight (rel_tol=1.2e-4, 72x2)", dict(use_neural=True, use_schur=True, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=True, m_inner=72, max_restarts=2, rel_tol=1.2e-4)),
    ]:
        r = run_sumer_exp_ablation(spec_su, dl_t, dev, **kw)
        if r["diverged"]:
            zeroshot_ablation[lbl] = {"diverged": True, "diverged_step": r["diverged_step"], "q_pct": None, "disp_pct": None, "gpu_s": r["gpu_s"], "avg_k": r["avg_k"]}
            print(f"  {lbl:52s}: DIVERGED at step {r['diverged_step']}/224 ({r['gpu_s']:.1f}s)", flush=True)
        else:
            um = np.stack([r["u"], r["v"], r["w"]], axis=1)
            eq = round(rel_l2(r["q"][1:, act_su], qc_su[1:, act_su]), 3)
            ed = round(rel_l2(um[1:, :, act_su], uc_su[1:, :, act_su]), 3)
            zeroshot_ablation[lbl] = {"diverged": False, "q_pct": eq, "disp_pct": ed, "gpu_s": r["gpu_s"], "avg_k": r["avg_k"]}
            print(f"  {lbl:52s}: q={eq:6.2f}% | disp={ed:6.2f}% | avgK={r['avg_k']:.1f} | {r['gpu_s']:.1f}s", flush=True)

    all_out = {
        "suite1_freq_component_ablation": freq_ablation,
        "suite2_test_time_scaling": scaling,
        "suite3_time_component_ablation": time_ablation,
        "suite4_zeroshot_lowperm_ablation": zeroshot_ablation,
    }
    (OUT_DIR / "ablation_3d_results.json").write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    render_ablation_outputs(all_out)


def render_ablation_outputs(all_out: dict):
    freq_ablation = all_out["suite1_freq_component_ablation"]
    scaling = all_out["suite2_test_time_scaling"]
    time_ablation = all_out["suite3_time_component_ablation"]
    zeroshot_ablation = all_out["suite4_zeroshot_lowperm_ablation"]

    # =========================================================================
    # PUBLICATION-GRADE 2x2 ABLATION FIGURE
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2,
        "axes.titlesize": 10.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.2, "legend.fontsize": 7.5,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=240)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.89, bottom=0.08, wspace=0.22, hspace=0.35)
    fig.suptitle(
        "Controlled 3D Ablation Study Against Frozen Native COMSOL 6.4 Fine / Refined\n"
        "(Isolating Neural V-Cycle Preconditioner, Krylov Subspace, Material FiLM, Schur Scaling, Restarted CGS2 & Picard)",
        fontsize=11.5, fontweight="bold", y=0.968,
    )

    # Panel A: 3D Frequency Component Ablation
    ax = axes[0, 0]
    labels_a = ["SinglePass\n(784k, K=1)", "w/o Neural\n(Jacobi K=20)", "w/o Krylov\n& MinRes", "w/o Krylov\n(1D MinRes)", "w/o FiLM\n(K=20)", "Full Model\n(K=20, 585k)"]
    keys_a = [
        "SinglePass-3D-4x (784k, K=1)",
        "w/o Neural Precond (Jacobi-FGMRES K=20)",
        "w/o Krylov & MinRes (Fixed-Step Looped K=20)",
        "w/o Krylov (1D-MinRes Looped K=20)",
        "w/o Material FiLM (Krylov-Looped K=20)",
        "Full Krylov-Looped-3D (K=20, 585k)",
    ]
    x = np.arange(len(labels_a)); w = 0.25
    q_sun = [freq_ablation["Sun2019_Test10"][k]["q_pct"] for k in keys_a]
    q_ood_raw = [freq_ablation["Trench3D_HardOOD_840x"][k]["q_pct"] for k in keys_a]
    q_ood = [min(v, 115.0) for v in q_ood_raw]
    q_zh = [freq_ablation["Zhai2018_Fig14c_109x_ZeroShot"][k]["q_pct"] for k in keys_a]
    ax.bar(x - w, q_sun, w, color="#4e79a7", label="Sun 2019 Test 10 (ID)")
    bars_ood = ax.bar(x, q_ood, w, color="#f28e2b", label="HardOOD 840× Trench")
    for bi, raw_v in enumerate(q_ood_raw):
        if raw_v > 115.0:
            bars_ood[bi].set_hatch("//")
            bars_ood[bi].set_edgecolor("#7a3a00")
            ax.text(x[bi], 125.0, f"DIV\n({raw_v:.0f}%)", ha="center", va="bottom", fontsize=6.5, color="#b00020", fontweight="bold")
    ax.bar(x + w, q_zh, w, color="#59a14f", label="Zhai 2018 109.5× (Zero-Shot)")
    ax.axhline(3.0, color="#d62728", ls="--", lw=1.3, label="3% Precision Gate")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 290.0)
    ax.set_xticks(x); ax.set_xticklabels(labels_a, fontsize=7.6)
    ax.set_ylabel("Pore-Pressure Error vs COMSOL Fine (%)")
    ax.set_title("(a) 3D Frequency Component Ablation (Pore Pressure q)")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    for bi, (xi, val) in enumerate(zip(x + w, q_zh)):
        x_off = 0.08 if bi == 2 else 0.0
        ax.text(xi + x_off, val * 1.14, f"{val:.1f}%" if val >= 10 else f"{val:.2f}%", ha="center", va="bottom", fontsize=6.6, color="#265921", fontweight="bold")

    # Panel B: Test-Time Compute Scaling Law (K = 1..28)
    ax = axes[0, 1]
    ks = scaling["Trench3D_HardOOD_840x"]["K"]
    ax.semilogy(ks, scaling["Trench3D_HardOOD_840x"]["jacobi_q"], "s--", color="#7f7f7f", lw=1.7, ms=5, label="HardOOD 840×: w/o Neural (Jacobi-FGMRES)")
    ax.semilogy(ks, scaling["Trench3D_HardOOD_840x"]["minres_q"], "^:", color="#f28e2b", lw=1.8, ms=5.5, label="HardOOD 840×: w/o Krylov (1D MinRes)")
    ax.semilogy(ks, scaling["Trench3D_HardOOD_840x"]["krylov_q"], "o-", color="#d62728", lw=2.3, ms=6, label="HardOOD 840×: Full Krylov-Looped-3D")
    ax.semilogy(ks, scaling["Zhai2018_Fig14c_109x_ZeroShot"]["jacobi_q"], "s--", color="#bcbd22", lw=1.5, ms=4.5, alpha=0.85, label="Zero-Shot Zhai 109.5×: w/o Neural (Jacobi)")
    ax.semilogy(ks, scaling["Zhai2018_Fig14c_109x_ZeroShot"]["krylov_q"], "*-", color="#1f5aa6", lw=2.3, ms=7.5, label="Zero-Shot Zhai 109.5×: Full Krylov-Looped")
    ax.axhline(3.0, color="#333333", ls="--", lw=1.2, alpha=0.7)
    ax.text(17.5, 3.45, "3% Gate vs COMSOL Fine", fontsize=7.6, color="#333333", fontweight="bold")
    ax.set_xlabel("Test-Time Loop Depth K (Frozen 585k Weights, Zero Retraining)")
    ax.set_ylabel("Pore-Pressure Error vs COMSOL Fine (%)")
    ax.set_title("(b) Test-Time Compute Scaling Law (K = 1 → 28)")
    ax.set_xticks(ks)
    ax.set_ylim(0.6, 150.0)
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel C: 3D Time-Domain Liquefaction Component Ablation
    ax = axes[1, 0]
    keys_c = [
        ("AutoReg\n(320k)", "Autoregressive-3D-1x (320k, no physics)"),
        ("SinglePass\n(783k, K=1)", "SinglePass-Imp-3D-4x (783k, K=1)"),
        ("w/o Neural\n(Jacobi K=16)", "w/o Neural Precond (Jacobi-FGMRES K=16)"),
        ("w/o Krylov\n(MinRes K=16)", "w/o Krylov (DualLoop 1D-MinRes K=16)"),
        ("w/o FiLM\n(K=16)", "w/o Context FiLM (Krylov-DualLoop K=16)"),
        ("Full K=8\n(583k)", "Krylov-DualLoop-3D (K=8, 583k)"),
        ("Full K=16\n(583k)", "Full Krylov-DualLoop-3D (K=16, 583k)"),
    ]
    xc = np.arange(len(keys_c)); wc = 0.36
    qc = [time_ablation[k]["q_pct"] for _, k in keys_c]
    dc = [time_ablation[k]["disp_pct"] for _, k in keys_c]
    ax.bar(xc - wc / 2, qc, wc, color="#1f5aa6", label="Pore Pressure q vs COMSOL Fine (%)")
    ax.bar(xc + wc / 2, dc, wc, color="#e15759", label="3D Displacement vs COMSOL Fine (%)")
    ax.axhline(3.0, color="#2ca02c", ls="--", lw=1.3, label="3% Precision Gate")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 260.0)
    ax.set_xticks(xc); ax.set_xticklabels([l for l, _ in keys_c], fontsize=7.5)
    ax.set_ylabel("48-Step Rollout Error vs COMSOL Fine (%)")
    ax.set_title("(c) 3D Time-Domain Liquefaction Ablation (574× Trench)")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    for xi, vq, vd in zip(xc, qc, dc):
        ax.text(xi - wc / 2, vq * 1.12, f"{vq:.1f}" if vq >= 10 else f"{vq:.2f}", ha="center", va="bottom", fontsize=6.6, color="#123a6d")
        ax.text(xi + wc / 2, vd * 1.12, f"{vd:.1f}" if vd >= 10 else f"{vd:.2f}", ha="center", va="bottom", fontsize=6.6, color="#9e2022")

    # Panel D: Strict Single-Variable Same-Budget (144-cap) Zero-Shot Low-Perm Ablation
    ax = axes[1, 1]
    full_key = "Full Zero-Shot (NN + Schur + F64-CGS2 + Picard, 4e-4)"
    if full_key not in zeroshot_ablation and "Full Zero-Shot (NN + Schur + F64-MGS2 + Picard)" in zeroshot_ablation:
        zeroshot_ablation[full_key] = zeroshot_ablation.pop("Full Zero-Shot (NN + Schur + F64-MGS2 + Picard)")
    small_key = "Small Budget (fixed 1-pass fp32 K=28)"
    if small_key not in zeroshot_ablation and "w/o Restart & CGS2 (fixed 1-pass fp32 K=28)" in zeroshot_ablation:
        zeroshot_ablation[small_key] = zeroshot_ablation.pop("w/o Restart & CGS2 (fixed 1-pass fp32 K=28)")
    candidate_keys_d = [
        ("Small K=28\n(1-pass)", small_key),
        ("w/o Schur\n(72×2)", "w/o Schur Scaling (same 72x2 budget)"),
        ("w/o Neural\n(Jacobi 72×2)", "w/o Neural Precond (Jacobi, same 72x2)"),
        ("w/o Picard\n(AB2 72×2)", "w/o 1-Step Picard (AB2 extrap, same 72x2)"),
        ("w/o Restart\n(144×1)", "w/o Restart (1-pass 144x1, same 144 cap)"),
        ("1-Pass CGS\n(72×2)", "1-Pass CGS only (same 72x2, no 2nd orth)"),
        ("FP32 CGS2\n(72×2)", "FP32 CGS2 only (same 72x2, FP64 H-solve)"),
        ("Full 4e-4\n(72×2)", full_key),
        ("Full 1.2e-4\n(72×2)", "Full Zero-Shot Tight (rel_tol=1.2e-4, 72x2)"),
    ]
    keys_d = [(l, k) for l, k in candidate_keys_d if k in zeroshot_ablation]
    xd = np.arange(len(keys_d)); wd = 0.36
    qd_vals, dd_vals, div_flags = [], [], []
    for _, k in keys_d:
        r = zeroshot_ablation[k]
        if r["diverged"]:
            qd_vals.append(120.0); dd_vals.append(120.0); div_flags.append(f"DIV\n(step {r['diverged_step']})")
        else:
            qd_vals.append(r["q_pct"]); dd_vals.append(r["disp_pct"]); div_flags.append(None)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.bar(xd - wd / 2, qd_vals, wd, color=["#bdbdbd" if f else "#1f5aa6" for f in div_flags], hatch=["//" if f else "" for f in div_flags], edgecolor="#333333", lw=0.6)
    ax.bar(xd + wd / 2, dd_vals, wd, color=["#d9d9d9" if f else "#e15759" for f in div_flags], hatch=["//" if f else "" for f in div_flags], edgecolor="#333333", lw=0.6)
    ax.axhline(3.0, color="#2ca02c", ls="--", lw=1.3)
    ax.set_yscale("log")
    ax.set_ylim(1.0, 280.0)
    ax.set_xticks(xd); ax.set_xticklabels([l for l, _ in keys_d], fontsize=6.1)
    ax.set_ylabel("14-Wave Rollout Error vs COMSOL Refined (%)")
    ax.set_title("(d) Strict Same-Budget (144-Cap) Zero-Shot Low-Perm Ablation")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#2ca02c", ls="--", lw=1.3, label="3% Precision Gate"),
            Patch(facecolor="#1f5aa6", edgecolor="#333333", lw=0.6, label="Pore Pressure q vs COMSOL Refined (%)"),
            Patch(facecolor="#e15759", edgecolor="#333333", lw=0.6, label="3D Displacement vs COMSOL Refined (%)"),
        ],
        loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0,
    )
    for xi, vq, vd, fl in zip(xd, qd_vals, dd_vals, div_flags):
        if fl:
            ax.text(xi, 130.0, fl, ha="center", va="bottom", fontsize=6.8, color="#b00020", fontweight="bold")
        else:
            ax.text(xi - wd / 2, vq * 1.12, f"{vq:.2f}", ha="center", va="bottom", fontsize=5.6, color="#123a6d", fontweight="bold")
            ax.text(xi + wd / 2, vd * 1.12, f"{vd:.2f}", ha="center", va="bottom", fontsize=5.6, color="#9e2022", fontweight="bold")

    out_png = OUT_DIR / "ablation_study_3d.png"
    fig.savefig(out_png, dpi=240)
    plt.close(fig)

    md = ["# 3D Controlled Ablation Study Report\n"]
    md.append("## 1. 3D Frequency Component Ablation (vs Native COMSOL 6.4 Fine)\n")
    md.append("| Variant | Sun 2019 Test 10 (`q / disp`) | HardOOD 840× (`q / disp`) | Zero-Shot Zhai 109.5× (`q / disp`) |")
    md.append("|---|---:|---:|---:|")
    for k in keys_a:
        s = freq_ablation["Sun2019_Test10"][k]
        o = freq_ablation["Trench3D_HardOOD_840x"][k]
        z = freq_ablation["Zhai2018_Fig14c_109x_ZeroShot"][k]
        md.append(f"| {k} | `{s['q_pct']:.2f}% / {s['disp_pct']:.2f}%` | `{o['q_pct']:.2f}% / {o['disp_pct']:.2f}%` | `{z['q_pct']:.2f}% / {z['disp_pct']:.2f}%` |")

    md.append("\n## 2. 3D Time-Domain Liquefaction Ablation (`Sumer2006_Trench3D_Time` 574×, 48 steps vs COMSOL Fine)\n")
    md.append("| Variant | Pore Pressure `q` (%) | 3D Disp (%) | GPU Time (s) |")
    md.append("|---|---:|---:|---:|")
    for _, k in keys_c:
        r = time_ablation[k]
        md.append(f"| {k} | `{r['q_pct']:.2f}%` | `{r['disp_pct']:.2f}%` | `{r['gpu_s']:.2f}` |")

    md.append("\n## 3. Strict Single-Variable Same-Budget (72×2) Zero-Shot Low-Permeability Ablation (`Sumer2006 Test 10`, $k=10^{-6}$ m/s vs COMSOL Refined1)\n")
    md.append("| Variant | Status | Pore Pressure `q` (%) | 3D Disp (%) | Avg K / step | GPU Time (s) |")
    md.append("|---|---|---:|---:|---:|---:|")
    for _, k in keys_d:
        r = zeroshot_ablation[k]
        if r["diverged"]:
            md.append(f"| {k} | **DIVERGED** (step {r['diverged_step']}/224) | — | — | `{r['avg_k']:.1f}` | `{r['gpu_s']:.1f}` |")
        else:
            md.append(f"| {k} | Converged | **`{r['q_pct']:.2f}%`** | **`{r['disp_pct']:.2f}%`** | `{r['avg_k']:.1f}` | `{r['gpu_s']:.1f}` |")

    (OUT_DIR / "ablation_3d_results.json").write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "ABLATION_3D_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n=== Ablation Study Complete! ===", flush=True)
    print("Saved:", out_png)


def patch_suite4_counterexamples():
    """Run ONLY the two new same-budget (144-cap) counterexample controls (144x1 no-restart & 72x2 1-pass CGS)
    and append them cleanly into ablation_3d_results.json without overwriting Suites 1-3."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(R3D / "results" / "realistic_3d_checkpoints.pt", map_location=dev, weights_only=True)
    dl_t = RealisticDualLoopMPM3D(base=16).to(dev); dl_t.load_state_dict(ckpt["dl_t"]); dl_t.eval()
    lit_com = np.load(R3D / "literature_benchmarks" / "comsol_verification" / "comsol_lit_results.npz")
    act_su = lit_com["Sumer2006_Test10_Exp_active_mask"]
    qc_su = lit_com["Sumer2006_Test10_Exp_refined1_q"]
    uc_su = np.stack([lit_com["Sumer2006_Test10_Exp_refined1_u"], lit_com["Sumer2006_Test10_Exp_refined1_v"], lit_com["Sumer2006_Test10_Exp_refined1_w"]], axis=1)
    kw_s = solve_dispersion(2.0 * math.pi / 1.60, 0.42); p0_s = 9810.0 * 0.166 / (2.0 * math.cosh(kw_s * 0.42))
    spec_su = LiqExpSpec(
        case_id="Sumer2006_Test10_Exp", lx=0.90, ly=0.60, hs=0.17, water_depth=0.42, period=1.60, p0_pa=p0_s, kw=kw_s,
        k_soil=1.0e-6, G0=1.92e6, nu=0.29, storage=1.0e-8, gamma_w=9810.0, gamma_sub=10730.0, k0_lat=0.41, sigma_floor=100.0,
        has_pipe=True, pipe_radius=0.04, xc=0.0, zc=0.085, c_rate=0.58, csr_th=0.02, c_half=0.025, ru_max=0.98, alpha_soft=0.40,
        beta_fb=0.0, q_gain=1.35, steps_per_wave=16, n_waves=14, ramp_waves=1.5, nx_node=40, ny_node=12, nz_node=20, alpha_x=2.60, alpha_z=1.35,
    )
    all_out = json.loads((OUT_DIR / "ablation_3d_results.json").read_text(encoding="utf-8"))
    z_ab = all_out["suite4_zeroshot_lowperm_ablation"]
    for lbl, kw in [
        ("w/o Restart (1-pass 144x1, same 144 cap)", dict(use_neural=True, use_schur=True, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=True, m_inner=144, max_restarts=1, rel_tol=4.0e-4)),
        ("1-Pass CGS only (same 72x2, no 2nd orth)", dict(use_neural=True, use_schur=True, use_f64_cgs2=True, use_restart_cgs2=True, use_picard=True, two_pass_cgs=False, m_inner=72, max_restarts=2, rel_tol=4.0e-4)),
    ]:
        r = run_sumer_exp_ablation(spec_su, dl_t, dev, **kw)
        if r["diverged"]:
            z_ab[lbl] = {"diverged": True, "diverged_step": r["diverged_step"], "q_pct": None, "disp_pct": None, "gpu_s": r["gpu_s"], "avg_k": r["avg_k"]}
            print(f"  {lbl}: DIVERGED step {r['diverged_step']}", flush=True)
        else:
            um = np.stack([r["u"], r["v"], r["w"]], axis=1)
            eq = round(rel_l2(r["q"][1:, act_su], qc_su[1:, act_su]), 3)
            ed = round(rel_l2(um[1:, :, act_su], uc_su[1:, :, act_su]), 3)
            z_ab[lbl] = {"diverged": False, "q_pct": eq, "disp_pct": ed, "gpu_s": r["gpu_s"], "avg_k": r["avg_k"]}
            print(f"  {lbl}: q={eq:.3f}% | disp={ed:.3f}% | avgK={r['avg_k']:.1f} | {r['gpu_s']:.1f}s", flush=True)
    render_ablation_outputs(all_out)


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        render_ablation_outputs(json.loads((OUT_DIR / "ablation_3d_results.json").read_text(encoding="utf-8")))
    elif "--patch-suite4" in sys.argv:
        patch_suite4_counterexamples()
    else:
        main()
