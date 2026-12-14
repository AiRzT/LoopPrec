"""Train & Evaluate High-Precision 3D Frequency + Time Looped-MPM Operators (<3% Target vs COMSOL 6.4 Fine).

Upgrades in Precision v2:
  1. Pipe-clustered stretched grid (Nz=20, Ny=12, Nx=40, alpha_x=2.90, alpha_z=1.45, 9,600 nodes)
     + exact 4x4 sub-cell pipe-cut volume integration + continuous 3D trilinear log10k(x, y, z)
     matching COMSOL 6.4 `% Grid` interpolation identically.
  2. 2nd-order BDF2 time integration (dt = T/16, 48 substeps -> 24 exact COMSOL timestamps)
     + 2nd-order trapezoidal liquefaction r_u update + LU-GMRES exact data generation.
  3. Wider zero-bias V-cycle (base=16, ~585k params < SinglePass-4x 784k params) trained with
     displacement-balanced physics loss (1.15x disp weight) + differentiable 1D MinRes.
  4. Same-budget GPU Batched Krylov-Looped FGMRES(K) (exact same K V-cycle & matvec calls as
     1D-MinRes, eliminating saddle-point zig-zagging on Hard-OOD & multi-wave rollouts).
  5. Direct evaluation on the 4 frozen COMSOL 6.4 Fine benchmarks loaded verbatim from
     `comsol_verification/cases_manifest.json` + `log10k_*.txt` (strictly held out from training).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import torch

from looped_mpm.models import count_parameters
from looped_mpm.models_3d import pack_complex_4, pack_real_4
from realistic_3d.realistic_models_3d import (
    RealisticAutoregressive3D,
    RealisticDualLoopMPM3D,
    RealisticLoopedMPM3D,
    RealisticSinglePassImp3D,
    RealisticSinglePassUNet3D,
    batched_krylov_freq_3d,
    batched_krylov_time_3d,
    make_warm_start_roller_3d,
    realistic_fgmres_freq_3d,
    realistic_fgmres_time_3d,
)
from realistic_3d.realistic_mpm_3d import (
    RealisticFlume3DConfig,
    RealisticTimeFlume3DConfig,
    StretchedMPMGeometry3D,
    eval_field_on_points_3d,
    generate_realistic_trench_case_3d,
    load_comsol_grid_log10k,
    solve_realistic_freq_exact_3d,
)
from realistic_3d.realistic_time_mpm_3d import (
    BatchedRealisticMPM3D,
    BatchedRealisticTimeMPM3D,
    simulate_realistic_time_exact_3d,
)

ROOT = Path(__file__).resolve().parent
COMSOL_DIR = ROOT / "comsol_verification"
OUT_DIR = ROOT / "results"
NUM_WORKERS = 8

_FG_CACHE = None
_TG_CACHE = None


def _freq_worker(args):
    cfg, case = args
    global _FG_CACHE
    if _FG_CACHE is None or _FG_CACHE.cfg != cfg:
        _FG_CACHE = StretchedMPMGeometry3D(cfg)
    return solve_realistic_freq_exact_3d(_FG_CACHE, case)


def _time_worker(args):
    tcfg, case, n_steps = args
    global _TG_CACHE
    if _TG_CACHE is None or _TG_CACHE.cfg != tcfg:
        _TG_CACHE = StretchedMPMGeometry3D(tcfg)
    return simulate_realistic_time_exact_3d(_TG_CACHE, tcfg, case, n_steps=n_steps)


def load_comsol_benchmark_case(cmeta: Dict) -> Dict:
    """Construct exact case dict from frozen COMSOL cases_manifest.json + log10k_*.txt."""
    gxs, gys, gzs, gvals = load_comsol_grid_log10k(str(COMSOL_DIR / cmeta["log10k_grid_file"]))
    return {
        "name": cmeta["case_id"],
        "log10k": gvals.astype(np.float32),
        "log10k_grid": (gxs, gys, gzs, gvals),
        "period": float(cmeta["period_s"]),
        "water_depth": float(cmeta["water_depth_m"]),
        "wave_height": float(cmeta["wave_height_m"]),
        "p0_pa": float(cmeta["p0_pa"]),
        "burial_bD": float(cmeta["burial_bD"]),
        "xc": float(cmeta["xc"]),
        "zc": float(cmeta["zc"]),
        "beta_deg": float(cmeta["beta_deg"]),
        "kw": float(cmeta["kw"]),
        "kx": float(cmeta["kx"]),
        "ky": float(cmeta["ky"]),
        "has_pipe": True,
    }


def build_freq_split(cfg: RealisticFlume3DConfig, geom: StretchedMPMGeometry3D, n: int, seed: int, hard_ood: bool, allow_uniform: bool, device):
    rng = np.random.default_rng(seed)
    cases = [
        generate_realistic_trench_case_3d(rng, cfg, geom.x_cells_1d, geom.y_cells_1d, geom.z_cells_1d, hard_ood=hard_ood, allow_uniform=allow_uniform)
        for _ in range(n)
    ]
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        sols = list(ex.map(_freq_worker, [(cfg, c) for c in cases]))
    return pack_freq_cases(cases, sols, device)


def pack_freq_cases(cases: List[Dict], sols: List[Dict], device) -> Dict[str, torch.Tensor]:
    contrasts = [float(10.0 ** np.ptp(c["log10k"])) for c in cases]
    return {
        "u": torch.tensor(np.stack([s["u"] for s in sols]), device=device),
        "v": torch.tensor(np.stack([s["v"] for s in sols]), device=device),
        "w": torch.tensor(np.stack([s["w"] for s in sols]), device=device),
        "q": torch.tensor(np.stack([s["q"] for s in sols]), device=device),
        "q_col": torch.tensor(np.stack([s["q_col"] for s in sols]), device=device),
        "u_free": torch.tensor(np.stack([s["u_free"] for s in sols]), device=device),
        "v_free": torch.tensor(np.stack([s["v_free"] for s in sols]), device=device),
        "w_free": torch.tensor(np.stack([s["w_free"] for s in sols]), device=device),
        "flu_free": torch.tensor(np.stack([s["flu_free"] for s in sols]), device=device),
        "active_node": torch.tensor(np.stack([s["active_node"] for s in sols]), device=device),
        "nodal_vol": torch.tensor(np.stack([s["nodal_vol"] for s in sols]), device=device),
        "fw_top": torch.tensor(np.stack([s["fw_top"] for s in sols]), device=device),
        "vol_mp": torch.tensor(np.stack([s["vol_mp"] for s in sols]), device=device),
        "kr_mp": torch.tensor(np.stack([s["kr_mp"] for s in sols]), device=device),
        "pen_conn": torch.tensor(np.stack([s["pen_conn"] for s in sols]), dtype=torch.long, device=device),
        "pen_N": torch.tensor(np.stack([s["pen_N"] for s in sols]), device=device),
        "pen_w": torch.tensor(np.stack([s["pen_w"] for s in sols]), device=device),
        "mp_num": torch.tensor([s["mp_num"] for s in sols], dtype=torch.float32, device=device),
        "me_num": torch.tensor([s["me_num"] for s in sols], dtype=torch.float32, device=device),
        "kx": torch.tensor([c["kx"] for c in cases], dtype=torch.float32, device=device),
        "ky": torch.tensor([c["ky"] for c in cases], dtype=torch.float32, device=device),
        "xc": torch.tensor([c["xc"] for c in cases], dtype=torch.float32, device=device),
        "zc": torch.tensor([c["zc"] for c in cases], dtype=torch.float32, device=device),
        "contrast": torch.tensor(contrasts, dtype=torch.float32, device=device),
    }


def pack_time_cases(cases: List[Dict], trajs: List[Dict], device) -> Dict[str, torch.Tensor]:
    contrasts = [float(10.0 ** np.ptp(c["log10k"])) for c in cases]
    return {
        "vol_mp": torch.tensor(np.stack([t["vol_mp"] for t in trajs]), device=device),
        "kr_mp": torch.tensor(np.stack([t["kr_mp"] for t in trajs]), device=device),
        "pen_conn": torch.tensor(np.stack([t["pen_conn"] for t in trajs]), dtype=torch.long, device=device),
        "pen_N": torch.tensor(np.stack([t["pen_N"] for t in trajs]), device=device),
        "pen_w": torch.tensor(np.stack([t["pen_w"] for t in trajs]), device=device),
        "cp_num": torch.tensor([t["cp_num"] for t in trajs], dtype=torch.float32, device=device),
        "ce_num": torch.tensor([t["ce_num"] for t in trajs], dtype=torch.float32, device=device),
        "p0_pa": torch.tensor([t["p0_pa"] for t in trajs], dtype=torch.float32, device=device),
        "period": torch.tensor([t["period"] for t in trajs], dtype=torch.float32, device=device),
        "u_free": torch.tensor(np.stack([t["u_free"] for t in trajs]), device=device),
        "v_free": torch.tensor(np.stack([t["v_free"] for t in trajs]), device=device),
        "w_free": torch.tensor(np.stack([t["w_free"] for t in trajs]), device=device),
        "flu_free": torch.tensor(np.stack([t["flu_free"] for t in trajs]), device=device),
        "active_node": torch.tensor(np.stack([t["active_node"] for t in trajs]), device=device),
        "nodal_vol": torch.tensor(np.stack([t["nodal_vol"] for t in trajs]), device=device),
        "xc": torch.tensor([t["xc"] for t in trajs], dtype=torch.float32, device=device),
        "zc": torch.tensor([t["zc"] for t in trajs], dtype=torch.float32, device=device),
        "u_hist": torch.tensor(np.stack([t["u_hist"] for t in trajs]), device=device),
        "v_hist": torch.tensor(np.stack([t["v_hist"] for t in trajs]), device=device),
        "w_hist": torch.tensor(np.stack([t["w_hist"] for t in trajs]), device=device),
        "q_hist": torch.tensor(np.stack([t["q_hist"] for t in trajs]), device=device),
        "g_hist": torch.tensor(np.stack([t["g_hist"] for t in trajs]), device=device),
        "bq_hist": torch.tensor(np.stack([t["bq_hist"] for t in trajs]), device=device),
        "fw_hist": torch.tensor(np.stack([t["fw_hist"] for t in trajs]), device=device),
        "qdir_hist": torch.tensor(np.stack([t["qdir_hist"] for t in trajs]), device=device),
        "contrast": torch.tensor(contrasts, dtype=torch.float32, device=device),
    }


def build_time_split(tcfg: RealisticTimeFlume3DConfig, geom: StretchedMPMGeometry3D, n: int, n_steps: int, seed: int, hard_ood: bool, allow_uniform: bool, device):
    rng = np.random.default_rng(seed)
    cases = [
        generate_realistic_trench_case_3d(rng, tcfg, geom.x_cells_1d, geom.y_cells_1d, geom.z_cells_1d, hard_ood=hard_ood, allow_uniform=allow_uniform)
        for _ in range(n)
    ]
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        trajs = list(ex.map(_time_worker, [(tcfg, c, n_steps) for c in cases]))
    return pack_time_cases(cases, trajs, device)


def sub(d: Dict[str, torch.Tensor], idx: torch.Tensor):
    return {k: v[idx] for k, v in d.items()}


def cb_time(split: Dict[str, torch.Tensor], idx: torch.Tensor):
    keys = (
        "vol_mp", "kr_mp", "pen_conn", "pen_N", "pen_w", "cp_num", "ce_num", "p0_pa", "period",
        "u_free", "v_free", "w_free", "flu_free", "active_node", "nodal_vol", "xc", "zc",
    )
    return {k: split[k][idx] for k in keys}


def rel_c(pred, gt, mask):
    d2 = ((pred - gt).real.square() + (pred - gt).imag.square()) * mask
    r2 = (gt.real.square() + gt.imag.square()) * mask
    return d2.flatten(1).sum(1) / r2.flatten(1).sum(1).clamp_min(1e-12)


def rel_vc(u, v, w, ug, vg, wg, mask):
    d2 = (
        (u - ug).real.square() + (u - ug).imag.square()
        + (v - vg).real.square() + (v - vg).imag.square()
        + (w - wg).real.square() + (w - wg).imag.square()
    ) * mask
    r2 = (
        ug.real.square() + ug.imag.square()
        + vg.real.square() + vg.imag.square()
        + wg.real.square() + wg.imag.square()
    ) * mask
    return d2.flatten(1).sum(1) / r2.flatten(1).sum(1).clamp_min(1e-12)


def rel_r(pred, gt, mask):
    d2 = (pred - gt).square() * mask
    r2 = gt.square() * mask
    return d2.flatten(1).sum(1) / r2.flatten(1).sum(1).clamp_min(1e-12)


def rel_vr(u, v, w, ug, vg, wg, mask):
    d2 = ((u - ug).square() + (v - vg).square() + (w - wg).square()) * mask
    r2 = (ug.square() + vg.square() + wg.square()) * mask
    return d2.flatten(1).sum(1) / r2.flatten(1).sum(1).clamp_min(1e-12)


def freq_res_sq(mpm, u, v, w, q, b, pre):
    return pack_complex_4(*mpm.preconditioned_residual(u, v, w, q, b, pre)).square().flatten(1).mean(1)


def time_res_sq(tmpm, u, v, w, q, fw, bq, g_mp, cb, pre):
    return pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw, bq, g_mp, cb, pre)).square().flatten(1).mean(1)


@torch.no_grad()
def eval_freq(model, mpm, split, steps=1, mode="minres"):
    """mode: 'single', 'minres', or 'krylov' (same-budget batched neural FGMRES(K))."""
    model.eval()
    t0 = time.perf_counter()
    pre = mpm.precompute_batch(split)
    z0 = torch.zeros_like(split["q_col"])
    r0 = freq_res_sq(mpm, z0, z0, z0, split["q_col"], split, pre).clamp_min(1e-20)
    if mode == "krylov":
        uk, vk, wk, qk = batched_krylov_freq_3d(mpm, split, pre, model, steps=steps)
    elif isinstance(model, RealisticLoopedMPM3D):
        uk, vk, wk, qk = model(mpm, split, pre, steps=steps, use_minres_step=True)[-1]
    else:
        uk, vk, wk, qk = model(mpm, split, pre, steps=1)[-1]
    if split["q"].device.type == "cuda":
        torch.cuda.synchronize()
    wt = time.perf_counter() - t0
    return {
        "k": steps,
        "q_pct": float(100.0 * rel_c(qk, split["q"], split["active_node"]).sqrt().mean().item()),
        "u_pct": float(100.0 * rel_vc(uk, vk, wk, split["u"], split["v"], split["w"], split["active_node"]).sqrt().mean().item()),
        "res_ratio": float((freq_res_sq(mpm, uk, vk, wk, qk, split, pre) / r0).sqrt().mean().item()),
        "batch_seconds": wt,
    }


def train_freq(mpm, tr, va, updates=1400, bs=6, lr=1.0e-3):
    dev = tr["q"].device; n_tr = tr["q"].shape[0]
    sp4 = RealisticSinglePassUNet3D(base=22).to(dev)
    looped = RealisticLoopedMPM3D(base=16).to(dev)
    print(f"  RealisticSinglePass-3D-4x: {count_parameters(sp4):,d} params", flush=True)
    print(f"  RealisticLooped-MPM-3D-1x: {count_parameters(looped):,d} params", flush=True)

    for name, mod, is_loop in [("SinglePass-3D-4x", sp4, False), ("Looped-MPM-3D-1x", looped, True)]:
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=2e-4)
        rng = torch.Generator(device=dev); rng.manual_seed(20261210)
        best_v, best_st = float("inf"), None
        for step in range(1, updates + 1):
            mod.train()
            b = sub(tr, torch.randint(0, n_tr, (bs,), generator=rng, device=dev))
            pre = mpm.precompute_batch(b)
            z0 = torch.zeros_like(b["q_col"])
            r0 = freq_res_sq(mpm, z0, z0, z0, b["q_col"], b, pre).clamp_min(1e-20)
            if not is_loop:
                u1, v1, w1, q1 = mod(mpm, b, pre)[-1]
                lc = (
                    rel_c(q1, b["q"], b["active_node"])
                    + 1.15 * rel_vc(u1, v1, w1, b["u"], b["v"], b["w"], b["active_node"])
                    + 0.20 * (freq_res_sq(mpm, u1, v1, w1, q1, b, pre) / r0)
                )
                loss = lc.mean() + 0.2 * lc.max()
            else:
                if step % 2 == 0:
                    det = int(torch.randint(1, 5, (1,), generator=rng, device=dev).item()); k_cur = det + 3
                else:
                    det = 0; k_cur = 4
                traj = mod(mpm, b, pre, steps=k_cur, detach_before=det, use_minres_step=True)
                act_t = traj[det:]
                ws = [float(i + 1) for i in range(len(act_t))]; wsum = sum(ws)
                loss = torch.tensor(0.0, device=dev)
                prev_r = freq_res_sq(
                    mpm,
                    traj[det - 1][0].detach() if det > 0 else z0,
                    traj[det - 1][1].detach() if det > 0 else z0,
                    traj[det - 1][2].detach() if det > 0 else z0,
                    traj[det - 1][3].detach() if det > 0 else b["q_col"],
                    b, pre,
                ).clamp_min(1e-20)
                for wt, (uk, vk, wk, qk) in zip(ws, act_t):
                    rk = freq_res_sq(mpm, uk, vk, wk, qk, b, pre)
                    contr = torch.relu((rk / prev_r).sqrt() - 0.65).square()
                    lc = (
                        rel_c(qk, b["q"], b["active_node"])
                        + 1.15 * rel_vc(uk, vk, wk, b["u"], b["v"], b["w"], b["active_node"])
                        + 0.25 * (rk / r0)
                        + 0.35 * contr
                    )
                    loss = loss + (wt / wsum) * (lc.mean() + 0.2 * lc.max())
                    prev_r = rk.detach().clamp_min(1e-20)

            opt.param_groups[0]["lr"] = lr * (0.06 + 0.47 * (1.0 + math.cos(math.pi * step / updates)))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()

            if step % 280 == 0 or step == updates:
                sc = eval_freq(mod, mpm, va, steps=(8 if is_loop else 1), mode=("krylov" if is_loop else "single"))
                vm = 0.5 * (sc["q_pct"] + sc["u_pct"])
                if vm < best_v:
                    best_v = vm; best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                print(f"[{name:18s}] step {step:4d}/{updates} | val q={sc['q_pct']:5.2f}% u={sc['u_pct']:5.2f}% res={sc['res_ratio']:.4f}", flush=True)
        if best_st is not None:
            mod.load_state_dict(best_st)
    return sp4, looped


@torch.no_grad()
def eval_time(kind: str, model, tmpm: BatchedRealisticTimeMPM3D, split, inner_steps=8, mode="minres", return_case0=False):
    """Closed-loop 2nd-order BDF2 rollout evaluation.
    kind: 'autoreg' | 'single_imp' | 'dualloop'
    mode: 'minres' | 'krylov' (same-budget batched neural FGMRES(K)) | 'hybrid'
    """
    model.eval()
    B, n_t, D, H, W = split["fw_hist"].shape
    dev = split["fw_hist"].device; P = split["vol_mp"].shape[1]
    cb = cb_time(split, torch.arange(B, device=dev))
    u = torch.zeros((B, D, H, W), device=dev); v = u.clone(); w = u.clone(); q = u.clone()
    q_mp_prev = torch.zeros((B, P), device=dev); ev_mp_prev = torch.zeros((B, P), device=dev)
    q_mp_cur = torch.zeros((B, P), device=dev); ev_mp_cur = torch.zeros((B, P), device=dev)
    ru = torch.zeros((B, P), device=dev); g = torch.ones_like(ru)
    ru_rate_prev = torch.zeros((B, P), device=dev); ru_rate_prev2 = torch.zeros((B, P), device=dev)

    s_pre = tmpm.precompute_step(cb, g, a_bdf=1.5) if kind == "autoreg" else None
    up, vp, wp, qp, rc, kc = [u], [v], [w], [q], [], []

    t0 = time.perf_counter()
    for s in range(n_t):
        fw, qd = split["fw_hist"][:, s], split["qdir_hist"][:, s]
        a_bdf = 1.0 if s == 0 else 1.5
        if kind == "autoreg":
            u, v, w, q = model.step_predict(tmpm, u, v, w, q, fw, qd, s_pre, cb)
            rc.append(1.0); kc.append(1.0)
        else:
            bq = tmpm.assemble_bdf2_rhs_from_particles(q_mp_cur, ev_mp_cur, q_mp_prev, ev_mp_prev, ru_rate_prev, ru_rate_prev2, s, cb)
            pre = tmpm.precompute_step(cb, g, a_bdf=a_bdf)
            u0, v0, w0, q0 = make_warm_start_roller_3d(u, v, w, q, qd, cb, tmpm.is_top)
            r0 = time_res_sq(tmpm, u0, v0, w0, q0, fw, bq, g, cb, pre).clamp_min(1e-20)
            if kind == "single_imp":
                u, v, w, q = model.solve_step(tmpm, u, v, w, q, fw, bq, qd, g, cb, pre=pre, a_bdf=a_bdf)[-1]
                kc.append(1.0)
            elif mode == "krylov":
                u, v, w, q = batched_krylov_time_3d(tmpm, u, v, w, q, fw, bq, qd, g, cb, model, pre=pre, steps=inner_steps, a_bdf=a_bdf)
                kc.append(float(inner_steps))
            else:
                u_prev, v_prev, w_prev, q_prev = u, v, w, q
                u, v, w, q = model.solve_step(tmpm, u, v, w, q, fw, bq, qd, g, cb, pre=pre, steps=inner_steps, use_minres_step=True, a_bdf=a_bdf)[-1]
                rk = (time_res_sq(tmpm, u, v, w, q, fw, bq, g, cb, pre) / r0).sqrt()
                k_step = float(inner_steps)
                if mode == "hybrid" and (rk > 0.010).any():
                    ks_b = []
                    for bi in range(B):
                        if float(rk[bi].item()) > 0.010:
                            cb1 = {k: val[bi : bi + 1] for k, val in cb.items()}
                            (uf, vf, wf, qf), hf = realistic_fgmres_time_3d(
                                tmpm, u_prev[bi:bi+1], v_prev[bi:bi+1], w_prev[bi:bi+1], q_prev[bi:bi+1],
                                fw[bi:bi+1], bq[bi:bi+1], qd[bi:bi+1], g[bi:bi+1], cb1,
                                neural_precond=model, max_iter=18, rel_tol=2e-3, a_bdf=a_bdf,
                            )
                            u[bi], v[bi], w[bi], q[bi] = uf[0], vf[0], wf[0], qf[0]
                            ks_b.append(inner_steps + len(hf) - 1)
                        else:
                            ks_b.append(inner_steps)
                    k_step = float(np.mean(ks_b))
                kc.append(k_step)
            rc.append(float((time_res_sq(tmpm, u, v, w, q, fw, bq, g, cb, pre) / r0).sqrt().mean().item()))

        q_mp_prev, ev_mp_prev = q_mp_cur, ev_mp_cur
        q_mp_cur, ev_mp_cur, ru, g, ru_rate_next = tmpm.advance_liquefaction_trapezoidal(u, v, w, q, ru, g, ru_rate_prev, cb)
        ru_rate_prev2, ru_rate_prev = ru_rate_prev, ru_rate_next
        up.append(u); vp.append(v); wp.append(w); qp.append(q)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    wt = time.perf_counter() - t0

    ua, va, wa, qa = torch.stack(up, 1)[:, 1:], torch.stack(vp, 1)[:, 1:], torch.stack(wp, 1)[:, 1:], torch.stack(qp, 1)[:, 1:]
    ug, vg, wg, qg = split["u_hist"][:, 1:], split["v_hist"][:, 1:], split["w_hist"][:, 1:], split["q_hist"][:, 1:]
    act_st = cb["active_node"].unsqueeze(1).expand_as(qa)
    ext = n_t // 2
    res = {
        "q_full_pct": float(100.0 * rel_r(qa, qg, act_st).sqrt().mean().item()),
        "q_extrap_pct": float(100.0 * rel_r(qa[:, ext:], qg[:, ext:], act_st[:, ext:]).sqrt().mean().item()),
        "u_full_pct": float(100.0 * rel_vr(ua, va, wa, ug, vg, wg, act_st).sqrt().mean().item()),
        "mean_res_ratio": float(np.mean(rc)),
        "mean_k_used": float(np.mean(kc)),
        "rollout_seconds": wt,
    }
    if return_case0:
        # Subsample every 2nd step (stride=2 for spw=16) so saved trajectory matches the 25 COMSOL frames (t=0, T/8, ..., 3T)!
        stride = max(1, tmpm.tcfg.steps_per_wave // 8)
        res["_u"] = torch.stack(up, 1)[0, ::stride].cpu().numpy()
        res["_v"] = torch.stack(vp, 1)[0, ::stride].cpu().numpy()
        res["_w"] = torch.stack(wp, 1)[0, ::stride].cpu().numpy()
        res["_q"] = torch.stack(qp, 1)[0, ::stride].cpu().numpy()
    return res


def train_time(tmpm: BatchedRealisticTimeMPM3D, tr, va, updates=1400, bs=6, lr=1.0e-3):
    dev = tr["u_hist"].device; n_c, n_t = tr["fw_hist"].shape[:2]
    ar = RealisticAutoregressive3D(base=14).to(dev)
    sp4 = RealisticSinglePassImp3D(base=22).to(dev)
    dl = RealisticDualLoopMPM3D(base=16).to(dev)
    print(f"  RealisticAutoregressive-3D-1x: {count_parameters(ar):,d} params", flush=True)
    print(f"  RealisticSinglePassImp-3D-4x : {count_parameters(sp4):,d} params", flush=True)
    print(f"  RealisticDualLoop-MPM-3D-1x  : {count_parameters(dl):,d} params", flush=True)

    for name, mod, kind in [("Autoregressive-3D", ar, "autoreg"), ("SinglePass-Imp-4x", sp4, "single_imp"), ("DualLoop-MPM-3D-1x", dl, "dualloop")]:
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=2e-4)
        rng = torch.Generator(device=dev); rng.manual_seed(20261210)
        best_v, best_st = float("inf"), None
        for step in range(1, updates + 1):
            mod.train()
            c_idx = torch.randint(0, n_c, (bs,), generator=rng, device=dev)
            cb = cb_time(tr, c_idx)
            if kind == "autoreg":
                ts0 = torch.randint(0, n_t - 3, (bs,), generator=rng, device=dev)
                s_pre = tmpm.precompute_step(cb, torch.ones_like(cb["vol_mp"]), a_bdf=1.5)
                uc, vc, wc, qc = tr["u_hist"][c_idx, ts0], tr["v_hist"][c_idx, ts0], tr["w_hist"][c_idx, ts0], tr["q_hist"][c_idx, ts0]
                loss = torch.tensor(0.0, device=dev)
                for h in range(3):
                    ts = ts0 + h
                    uc, vc, wc, qc = mod.step_predict(tmpm, uc, vc, wc, qc, tr["fw_hist"][c_idx, ts], tr["qdir_hist"][c_idx, ts], s_pre, cb)
                    lc = rel_r(qc, tr["q_hist"][c_idx, ts + 1], cb["active_node"]) + 1.15 * rel_vr(uc, vc, wc, tr["u_hist"][c_idx, ts + 1], tr["v_hist"][c_idx, ts + 1], tr["w_hist"][c_idx, ts + 1], cb["active_node"])
                    loss = loss + lc.mean() / 3.0
                    if h == 0 and step % 2 == 0:
                        uc, vc, wc, qc = uc.detach(), vc.detach(), wc.detach(), qc.detach()
            else:
                # 8% of batches train step 0 (BE, a_bdf=1.0); 92% train steps 1..n_t-1 (BDF2, a_bdf=1.5)
                if step % 12 == 0:
                    ts = torch.zeros((bs,), dtype=torch.long, device=dev)
                    a_bdf = 1.0
                else:
                    ts = torch.randint(1, n_t, (bs,), generator=rng, device=dev)
                    a_bdf = 1.5
                un, vn, wn, qn = tr["u_hist"][c_idx, ts], tr["v_hist"][c_idx, ts], tr["w_hist"][c_idx, ts], tr["q_hist"][c_idx, ts]
                ug, vg, wg, qg = tr["u_hist"][c_idx, ts + 1], tr["v_hist"][c_idx, ts + 1], tr["w_hist"][c_idx, ts + 1], tr["q_hist"][c_idx, ts + 1]
                gn, fws, bqs, qds = tr["g_hist"][c_idx, ts], tr["fw_hist"][c_idx, ts], tr["bq_hist"][c_idx, ts], tr["qdir_hist"][c_idx, ts]
                pre = tmpm.precompute_step(cb, gn, a_bdf=a_bdf)
                u0, v0, w0, q0 = make_warm_start_roller_3d(un, vn, wn, qn, qds, cb, tmpm.is_top)
                r0 = time_res_sq(tmpm, u0, v0, w0, q0, fws, bqs, gn, cb, pre).clamp_min(1e-20)
                if kind == "single_imp":
                    u1, v1, w1, q1 = mod.solve_step(tmpm, un, vn, wn, qn, fws, bqs, qds, gn, cb, pre=pre, a_bdf=a_bdf)[-1]
                    lc = (
                        rel_r(q1, qg, cb["active_node"])
                        + 1.15 * rel_vr(u1, v1, w1, ug, vg, wg, cb["active_node"])
                        + 0.20 * (time_res_sq(tmpm, u1, v1, w1, q1, fws, bqs, gn, cb, pre) / r0)
                    )
                    loss = lc.mean() + 0.2 * lc.max()
                else:
                    if step % 2 == 0:
                        det = int(torch.randint(1, 5, (1,), generator=rng, device=dev).item()); k_cur = det + 3
                    else:
                        det = 0; k_cur = 4
                    traj = mod.solve_step(tmpm, un, vn, wn, qn, fws, bqs, qds, gn, cb, pre=pre, steps=k_cur, detach_before=det, use_minres_step=True, a_bdf=a_bdf)
                    act_t = traj[det:]
                    ws = [float(i + 1) for i in range(len(act_t))]; wsum = sum(ws)
                    loss = torch.tensor(0.0, device=dev)
                    prev_r = time_res_sq(
                        tmpm,
                        traj[det - 1][0].detach() if det > 0 else u0,
                        traj[det - 1][1].detach() if det > 0 else v0,
                        traj[det - 1][2].detach() if det > 0 else w0,
                        traj[det - 1][3].detach() if det > 0 else q0,
                        fws, bqs, gn, cb, pre,
                    ).clamp_min(1e-20)
                    for wt, (uk, vk, wk, qk) in zip(ws, act_t):
                        rk = time_res_sq(tmpm, uk, vk, wk, qk, fws, bqs, gn, cb, pre)
                        contr = torch.relu((rk / prev_r).sqrt() - 0.65).square()
                        lc = (
                            rel_r(qk, qg, cb["active_node"])
                            + 1.15 * rel_vr(uk, vk, wk, ug, vg, wg, cb["active_node"])
                            + 0.25 * (rk / r0)
                            + 0.35 * contr
                        )
                        loss = loss + (wt / wsum) * (lc.mean() + 0.2 * lc.max())
                        prev_r = rk.detach().clamp_min(1e-20)

            opt.param_groups[0]["lr"] = lr * (0.06 + 0.47 * (1.0 + math.cos(math.pi * step / updates)))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()

            if step % 280 == 0 or step == updates:
                sc = eval_time(kind, mod, tmpm, va, inner_steps=6, mode=("krylov" if kind == "dualloop" else "minres"))
                vm = 0.5 * (sc["q_full_pct"] + sc["u_full_pct"])
                if vm < best_v:
                    best_v = vm; best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                print(f"[{name:18s}] step {step:4d}/{updates} | val 24-step q={sc['q_full_pct']:5.2f}% u={sc['u_full_pct']:5.2f}% res={sc['mean_res_ratio']:.4f}", flush=True)
        if best_st is not None:
            mod.load_state_dict(best_st)
    return ar, sp4, dl


def project_field_to_eval_grid(geom: StretchedMPMGeometry3D, field: np.ndarray, eval_grid: Dict[str, np.ndarray]) -> np.ndarray:
    """Project a 20x12x40 field onto the frozen 16x12x32 COMSOL eval_grid via exact H8 trilinear interpolation."""
    ZN, YN, XN = np.meshgrid(eval_grid["z_nodes"], eval_grid["y_nodes"], eval_grid["x_nodes"], indexing="ij")
    out = eval_field_on_points_3d(geom, field, XN.ravel(), YN.ravel(), ZN.ravel())
    return out.reshape(ZN.shape)


def project_time_to_eval_grid(geom: StretchedMPMGeometry3D, hist: np.ndarray, eval_grid: Dict[str, np.ndarray]) -> np.ndarray:
    """Project [T, 20, 12, 40] history onto frozen [T, 16, 12, 32] COMSOL eval_grid."""
    return np.stack([project_field_to_eval_grid(geom, hist[t], eval_grid) for t in range(hist.shape[0])], axis=0)


def main():
    audit_path = OUT_DIR / "comsol_independent_audit.json"
    if not audit_path.exists():
        raise RuntimeError("Run audit_comsol_3d.py first!")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("overall_audit_pass", False):
        raise RuntimeError("COMSOL independent audit did NOT pass!")

    manifest = json.loads((COMSOL_DIR / "cases_manifest.json").read_text(encoding="utf-8"))
    manifest_by_id = {c["case_id"]: c for c in manifest["cases"]}
    eval_grid = np.load(COMSOL_DIR / "eval_grid.npz")

    torch.manual_seed(20261210)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Precision v2 Training (20x12x40 + Trilinear k + Cut4 + 2nd-Order BDF2 + Krylov-Looped) on {dev} ===", flush=True)

    fcfg = RealisticFlume3DConfig(); tcfg = RealisticTimeFlume3DConfig()
    fgeom = StretchedMPMGeometry3D(fcfg); tgeom = StretchedMPMGeometry3D(tcfg)
    mpm3 = BatchedRealisticMPM3D(fgeom, dev); tmpm3 = BatchedRealisticTimeMPM3D(tgeom, tcfg, dev)

    # 1. Frequency-Domain Datasets + Exact COMSOL Benchmarks
    t0 = time.perf_counter()
    print("\n[1/4] Building 20x12x40 Frequency-Domain datasets (56 train / 8 val / 12 ID / 12 OOD + 3 COMSOL)...", flush=True)
    f_tr = build_freq_split(fcfg, fgeom, 56, seed=9111, hard_ood=False, allow_uniform=True, device=dev)
    f_va = build_freq_split(fcfg, fgeom, 8, seed=9212, hard_ood=False, allow_uniform=True, device=dev)
    f_id = build_freq_split(fcfg, fgeom, 12, seed=9313, hard_ood=False, allow_uniform=False, device=dev)
    f_ood = build_freq_split(fcfg, fgeom, 12, seed=9414, hard_ood=True, allow_uniform=False, device=dev)

    c_sun = load_comsol_benchmark_case(manifest_by_id["Sun2019_Test10"])
    c_cid = load_comsol_benchmark_case(manifest_by_id["Trench3D_ID_Oblique"])
    c_cood = load_comsol_benchmark_case(manifest_by_id["Trench3D_HardOOD_Oblique"])
    with ProcessPoolExecutor(max_workers=3) as ex:
        s_sun, s_cid, s_cood = list(ex.map(_freq_worker, [(fcfg, c_sun), (fcfg, c_cid), (fcfg, c_cood)]))
    f_sun = pack_freq_cases([c_sun], [s_sun], dev)
    f_cid = pack_freq_cases([c_cid], [s_cid], dev)
    f_cood = pack_freq_cases([c_cood], [s_cood], dev)
    print(f"Built Freq datasets in {time.perf_counter()-t0:.1f}s | ID med contrast={f_id['contrast'].median().item():.0f}x, OOD={f_ood['contrast'].median().item():.0f}x", flush=True)

    print("\n[2/4] Training Precision v2 3D Frequency-Domain operators...", flush=True)
    sp4_f, looped_f = train_freq(mpm3, f_tr, f_va, updates=1400, bs=6, lr=1.0e-3)

    freq_res = {}
    for tag, sp_d in [("Freq_ID", f_id), ("Freq_HardOOD", f_ood), ("Sun2019_Test10", f_sun), ("COMSOL_TrenchID", f_cid), ("COMSOL_TrenchOOD", f_cood)]:
        freq_res[tag] = {
            "SinglePass-3D-4x": eval_freq(sp4_f, mpm3, sp_d, steps=1, mode="single"),
            "Looped-MPM-3D-K8": eval_freq(looped_f, mpm3, sp_d, steps=8, mode="minres"),
            "Looped-MPM-3D-K12": eval_freq(looped_f, mpm3, sp_d, steps=12, mode="minres"),
            "Krylov-Looped-3D-K8": eval_freq(looped_f, mpm3, sp_d, steps=8, mode="krylov"),
            "Krylov-Looped-3D-K12": eval_freq(looped_f, mpm3, sp_d, steps=12, mode="krylov"),
            "Krylov-Looped-3D-K16": eval_freq(looped_f, mpm3, sp_d, steps=16, mode="krylov"),
            "Krylov-Looped-3D-K20": eval_freq(looped_f, mpm3, sp_d, steps=20, mode="krylov"),
        }
    print("Freq eval summary:", json.dumps(freq_res, indent=2), flush=True)

    # Capture predictions on the 3 frozen COMSOL Frequency benchmarks (native 20x12x40 AND projected onto eval_grid 16x12x32)
    with torch.no_grad():
        def cap_f(sp_d):
            b0 = sub(sp_d, torch.tensor([0], device=dev))
            p0 = mpm3.precompute_batch(b0)
            s4 = sp4_f(mpm3, b0, p0)[-1]
            l12 = looped_f(mpm3, b0, p0, steps=12, use_minres_step=True)[-1]
            k12 = batched_krylov_freq_3d(mpm3, b0, p0, looped_f, steps=12)
            k20 = batched_krylov_freq_3d(mpm3, b0, p0, looped_f, steps=20)
            fg, hf = realistic_fgmres_freq_3d(mpm3, b0, neural_precond=looped_f, max_iter=20, rel_tol=1e-3)
            return {
                "sp4": tuple(x[0].cpu().numpy() for x in s4),
                "l12": tuple(x[0].cpu().numpy() for x in l12),
                "k12": tuple(x[0].cpu().numpy() for x in k12),
                "k20": tuple(x[0].cpu().numpy() for x in k20),
                "fg": tuple(x[0].cpu().numpy() for x in fg),
                "fg_it": len(hf) - 1,
            }
        p_sun = cap_f(f_sun); p_cid = cap_f(f_cid); p_cood = cap_f(f_cood)

    del f_tr, f_va, f_id, f_ood, f_sun, f_cid, f_cood
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Time-Domain BDF2 Datasets + Exact COMSOL Sumer Benchmark
    t1 = time.perf_counter()
    print("\n[3/4] Building 20x12x40 BDF2 (spw=16) Time-Domain datasets (24 train / 6 val / 8 ID / 8 OOD + Sumer)...", flush=True)
    t_tr = build_time_split(tcfg, tgeom, 24, tcfg.n_steps_train_traj, seed=9511, hard_ood=False, allow_uniform=True, device=dev)
    t_va = build_time_split(tcfg, tgeom, 6, tcfg.n_steps_train_traj, seed=9512, hard_ood=False, allow_uniform=False, device=dev)
    t_id = build_time_split(tcfg, tgeom, 8, tcfg.n_steps_test_rollout, seed=9513, hard_ood=False, allow_uniform=False, device=dev)
    t_ood = build_time_split(tcfg, tgeom, 8, tcfg.n_steps_test_rollout, seed=9614, hard_ood=True, allow_uniform=False, device=dev)

    c_sumer = load_comsol_benchmark_case(manifest_by_id["Sumer2006_Trench3D_Time"])
    s_sumer = simulate_realistic_time_exact_3d(tgeom, tcfg, c_sumer, n_steps=tcfg.n_steps_test_rollout)
    t_sumer = pack_time_cases([c_sumer], [s_sumer], dev)
    print(f"Built BDF2 Time datasets in {time.perf_counter()-t1:.1f}s | min G/G0: ID={t_id['g_hist'].min().item():.3f}, OOD={t_ood['g_hist'].min().item():.3f}, Sumer={t_sumer['g_hist'].min().item():.3f}", flush=True)

    print("\n[4/4] Training Precision v2 3D Time-Domain BDF2 operators...", flush=True)
    ar_t, sp4_t, dl_t = train_time(tmpm3, t_tr, t_va, updates=1400, bs=6, lr=1.0e-3)

    time_res = {}
    for tag, sp_d in [("Time_ID", t_id), ("Time_HardOOD", t_ood), ("COMSOL_SumerTime", t_sumer)]:
        is_sumer = (tag == "COMSOL_SumerTime")
        r_ar = eval_time("autoreg", ar_t, tmpm3, sp_d, return_case0=is_sumer)
        r_sp4 = eval_time("single_imp", sp4_t, tmpm3, sp_d, return_case0=is_sumer)
        r_dl8 = eval_time("dualloop", dl_t, tmpm3, sp_d, inner_steps=8, mode="minres", return_case0=is_sumer)
        r_k6 = eval_time("dualloop", dl_t, tmpm3, sp_d, inner_steps=6, mode="krylov", return_case0=is_sumer)
        r_k8 = eval_time("dualloop", dl_t, tmpm3, sp_d, inner_steps=8, mode="krylov", return_case0=is_sumer)
        r_k12 = eval_time("dualloop", dl_t, tmpm3, sp_d, inner_steps=12, mode="krylov", return_case0=is_sumer)
        r_k16 = eval_time("dualloop", dl_t, tmpm3, sp_d, inner_steps=16, mode="krylov", return_case0=is_sumer)
        if is_sumer:
            cap_t = {}
            for kname, rd in [("ar", r_ar), ("sp4", r_sp4), ("dl8", r_dl8), ("k6", r_k6), ("k8", r_k8), ("k12", r_k12), ("k16", r_k16)]:
                for fkey in ("_u", "_v", "_w", "_q"):
                    cap_t[f"time_{kname}{fkey}"] = rd.pop(fkey)
        time_res[tag] = {
            "Autoregressive-3D-1x": r_ar,
            "SinglePass-Imp-3D-4x": r_sp4,
            "DualLoop-MPM-3D-K8": r_dl8,
            "Krylov-DualLoop-3D-K6": r_k6,
            "Krylov-DualLoop-3D-K8": r_k8,
            "Krylov-DualLoop-3D-K12": r_k12,
            "Krylov-DualLoop-3D-K16": r_k16,
        }
    print("Time eval summary:", json.dumps(time_res, indent=2), flush=True)

    # Save checkpoints (v2)
    torch.save({
        "version": "precision_v2_20x12x40_bdf2",
        "fcfg": fcfg.__dict__,
        "tcfg": tcfg.__dict__,
        "sp4_f": sp4_f.state_dict(), "looped_f": looped_f.state_dict(),
        "ar_t": ar_t.state_dict(), "sp4_t": sp4_t.state_dict(), "dl_t": dl_t.state_dict(),
    }, OUT_DIR / "realistic_3d_checkpoints.pt")

    # Save native 20x12x40 MPM refs + eval_grid-projected arrays for direct COMSOL 6.4 Fine comparison
    stride_t = tcfg.steps_per_wave // 8
    np.savez(
        OUT_DIR / "realistic_mpm_3d_refs.npz",
        x_nodes=fgeom.x_nodes_1d, y_nodes=fgeom.y_nodes_1d, z_nodes=fgeom.z_nodes_1d,
        # Native 20x12x40 refs
        sun_u=s_sun["u"], sun_v=s_sun["v"], sun_w=s_sun["w"], sun_q=s_sun["q"],
        id_u=s_cid["u"], id_v=s_cid["v"], id_w=s_cid["w"], id_q=s_cid["q"],
        ood_u=s_cood["u"], ood_v=s_cood["v"], ood_w=s_cood["w"], ood_q=s_cood["q"],
        time_u_hist=s_sumer["u_hist"][::stride_t], time_v_hist=s_sumer["v_hist"][::stride_t],
        time_w_hist=s_sumer["w_hist"][::stride_t], time_q_hist=s_sumer["q_hist"][::stride_t],
        time_min_g=float(s_sumer["g_hist"][:, s_sumer["vol_mp"] > 0].min()),
        # Projected onto frozen 16x12x32 eval_grid
        sun_u_eval=project_field_to_eval_grid(fgeom, s_sun["u"], eval_grid),
        sun_v_eval=project_field_to_eval_grid(fgeom, s_sun["v"], eval_grid),
        sun_w_eval=project_field_to_eval_grid(fgeom, s_sun["w"], eval_grid),
        sun_q_eval=project_field_to_eval_grid(fgeom, s_sun["q"], eval_grid),
        id_u_eval=project_field_to_eval_grid(fgeom, s_cid["u"], eval_grid),
        id_v_eval=project_field_to_eval_grid(fgeom, s_cid["v"], eval_grid),
        id_w_eval=project_field_to_eval_grid(fgeom, s_cid["w"], eval_grid),
        id_q_eval=project_field_to_eval_grid(fgeom, s_cid["q"], eval_grid),
        ood_u_eval=project_field_to_eval_grid(fgeom, s_cood["u"], eval_grid),
        ood_v_eval=project_field_to_eval_grid(fgeom, s_cood["v"], eval_grid),
        ood_w_eval=project_field_to_eval_grid(fgeom, s_cood["w"], eval_grid),
        ood_q_eval=project_field_to_eval_grid(fgeom, s_cood["q"], eval_grid),
        time_u_eval=project_time_to_eval_grid(tgeom, s_sumer["u_hist"][::stride_t], eval_grid),
        time_v_eval=project_time_to_eval_grid(tgeom, s_sumer["v_hist"][::stride_t], eval_grid),
        time_w_eval=project_time_to_eval_grid(tgeom, s_sumer["w_hist"][::stride_t], eval_grid),
        time_q_eval=project_time_to_eval_grid(tgeom, s_sumer["q_hist"][::stride_t], eval_grid),
    )

    # Save operator predictions (native 20x12x40)
    op_dict = {}
    for pfx, pd in [("sun", p_sun), ("id", p_cid), ("ood", p_cood)]:
        for mname in ("sp4", "l12", "k12", "k20", "fg"):
            for comp, arr in zip(("u", "v", "w", "q"), pd[mname]):
                op_dict[f"{pfx}_{mname}_{comp}"] = arr
        op_dict[f"{pfx}_fg_it"] = pd["fg_it"]
    op_dict.update(cap_t)
    np.savez(OUT_DIR / "realistic_3d_operator_preds.npz", **op_dict)

    summary = {
        "version": "precision_v2_20x12x40_bdf2_krylov",
        "grid": {"nz": fcfg.nz_node, "ny": fcfg.ny_node, "nx": fcfg.nx_node, "alpha_x": fcfg.alpha_x, "alpha_z": fcfg.alpha_z, "cut_sub": fcfg.cut_sub},
        "time_scheme": {"method": "BDF2", "steps_per_wave": tcfg.steps_per_wave, "train_steps": tcfg.n_steps_train_traj, "test_steps": tcfg.n_steps_test_rollout},
        "params": {
            "SinglePass-3D-4x (Freq)": count_parameters(sp4_f),
            "Looped-MPM-3D-1x (Freq)": count_parameters(looped_f),
            "Autoregressive-3D-1x (Time)": count_parameters(ar_t),
            "SinglePass-Imp-3D-4x (Time)": count_parameters(sp4_t),
            "DualLoop-MPM-3D-1x (Time)": count_parameters(dl_t),
        },
        "freq": freq_res,
        "time": time_res,
    }
    (OUT_DIR / "realistic_3d_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Precision v2 Realistic 3D Training Complete! ===", flush=True)


if __name__ == "__main__":
    main()
