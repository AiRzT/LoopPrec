"""3D Adaptive-K Test-Time Scaling Controller & Matrix-Free Neural-Preconditioned FGMRES Solvers."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from looped_mpm.models_3d import (
    DualLoopMPMOperator3D,
    LoopedMPMOperator3D,
    make_warm_start_3d,
    pack_complex_4,
    pack_real_4,
    unpack_complex_4,
    unpack_real_4,
)
from looped_mpm.mpm_3d_physics import BatchedMPMBiot3D
from looped_mpm.mpm_3d_time_physics import BatchedTimeMPMBiot3D


@torch.no_grad()
def adaptive_looped_time_step_3d(
    model: DualLoopMPMOperator3D,
    tmpm: BatchedTimeMPMBiot3D,
    u_n: torch.Tensor,
    v_n: torch.Tensor,
    w_n: torch.Tensor,
    q_n: torch.Tensor,
    fw_next: torch.Tensor,
    bq_n: torch.Tensor,
    qdir_next: torch.Tensor,
    g_mp_n: torch.Tensor,
    case_batch: Dict[str, torch.Tensor],
    rel_tol: float = 0.02,
    max_steps: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-case dynamic test-time scaling in 3D: freezes each case once ||r^(k)||/||r^(0)|| <= rel_tol."""
    pre = tmpm.precompute_step(case_batch, g_mp_n)
    gates = model.encode_step_context(pre["step_feats"])
    u, v, w, q = make_warm_start_3d(u_n, v_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)

    B = u.shape[0]
    r0 = pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, case_batch, pre))
    r0_norm = r0.flatten(1).norm(dim=1).clamp_min(1e-20)

    steps_used = torch.zeros(B, dtype=torch.long, device=u.device)
    active = torch.ones(B, dtype=torch.bool, device=u.device)

    for _ in range(max_steps):
        if not active.any():
            break
        ru, rv, rw, rq = tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, case_batch, pre)
        r4 = pack_real_4(ru, rv, rw, rq)
        rk_norm = r4.flatten(1).norm(dim=1)
        active = active & (rk_norm > (rel_tol * r0_norm))
        if not active.any():
            break

        rms = r4.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
        step4 = rms * model.apply_vcycle(r4 / rms.clamp_min(1e-20), gates)
        du, dv, dw, dq = unpack_real_4(step4, case_batch["disp_free"], case_batch["flu_free"])

        azu, azv, azw, azq = tmpm.apply_operator(du, dv, dw, dq, g_mp_n, case_batch)
        z0 = torch.zeros_like(azu)
        zu = torch.where(case_batch["disp_free"], azu / pre["du"], z0)
        zv = torch.where(case_batch["disp_free"], azv / pre["dv"], z0)
        zw = torch.where(case_batch["disp_free"], azw / pre["dw"], z0)
        zq = torch.where(case_batch["flu_free"], azq / pre["dp"], z0)
        z4 = pack_real_4(zu, zv, zw, zq)
        num = (z4 * r4).sum(dim=(1, 2, 3, 4))
        den = z4.square().sum(dim=(1, 2, 3, 4)).clamp_min(1e-24)
        alpha = torch.where(active, num / den, torch.zeros_like(num)).view(-1, 1, 1, 1)

        u = u + alpha * du
        v = v + alpha * dv
        w = w + alpha * dw
        q = q + alpha * dq
        steps_used = steps_used + active.long()

    return u, v, w, q, steps_used.clamp_min(1)


@torch.no_grad()
def matrix_free_fgmres_time_step_3d(
    tmpm: BatchedTimeMPMBiot3D,
    u_n: torch.Tensor,
    v_n: torch.Tensor,
    w_n: torch.Tensor,
    q_n: torch.Tensor,
    fw_next: torch.Tensor,
    bq_n: torch.Tensor,
    qdir_next: torch.Tensor,
    g_mp_n: torch.Tensor,
    case_batch: Dict[str, torch.Tensor],
    neural_precond: DualLoopMPMOperator3D | None = None,
    max_iter: int = 16,
    rel_tol: float = 1e-6,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], List[float]]:
    """Single-case (B=1) Matrix-Free Right-Preconditioned FGMRES on the 3D Implicit Two-Phase MPM System."""
    assert u_n.shape[0] == 1, "FGMRES helper operates on single-case slice B=1."
    pre = tmpm.precompute_step(case_batch, g_mp_n)
    gates = neural_precond.encode_step_context(pre["step_feats"]) if neural_precond is not None else None
    u, v, w, q = make_warm_start_3d(u_n, v_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)

    r4_0 = pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, case_batch, pre))
    v0 = r4_0.reshape(-1)
    beta = float(v0.norm().item())
    if beta < 1e-20:
        return (u, v, w, q), [0.0]

    V: List[torch.Tensor] = [v0 / beta]
    Z: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    H = np.zeros((max_iter + 1, max_iter), dtype=np.float64)
    rel_hist = [1.0]

    for j in range(max_iter):
        vj_4 = V[j].view_as(r4_0)
        if neural_precond is not None:
            rms = vj_4.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            z4 = rms * neural_precond.apply_vcycle(vj_4 / rms.clamp_min(1e-20), gates)
        else:
            z4 = vj_4
        zu, zv, zw, zq = unpack_real_4(z4, case_batch["disp_free"], case_batch["flu_free"])
        Z.append((zu, zv, zw, zq))

        azu, azv, azw, azq = tmpm.apply_operator(zu, zv, zw, zq, g_mp_n, case_batch)
        z0 = torch.zeros_like(azu)
        wu = torch.where(case_batch["disp_free"], azu / pre["du"], z0)
        wv = torch.where(case_batch["disp_free"], azv / pre["dv"], z0)
        ww = torch.where(case_batch["disp_free"], azw / pre["dw"], z0)
        wq = torch.where(case_batch["flu_free"], azq / pre["dp"], z0)
        w_vec = pack_real_4(wu, wv, ww, wq).reshape(-1)

        for i in range(j + 1):
            hij = float(torch.dot(w_vec, V[i]).item())
            H[i, j] = hij
            w_vec = w_vec - hij * V[i]
        h_next = float(w_vec.norm().item())
        H[j + 1, j] = h_next

        e1 = np.zeros(j + 2, dtype=np.float64)
        e1[0] = beta
        y, _, _, _ = np.linalg.lstsq(H[: j + 2, : j + 1], e1, rcond=None)
        res_est = float(np.linalg.norm(e1 - H[: j + 2, : j + 1] @ y)) / beta
        rel_hist.append(res_est)

        if h_next < 1e-14 or res_est <= rel_tol:
            break
        V.append(w_vec / h_next)

    m = len(Z)
    e1 = np.zeros(m + 1, dtype=np.float64)
    e1[0] = beta
    y, _, _, _ = np.linalg.lstsq(H[: m + 1, :m], e1, rcond=None)
    for j in range(m):
        yj = float(y[j])
        u = u + yj * Z[j][0]
        v = v + yj * Z[j][1]
        w = w + yj * Z[j][2]
        q = q + yj * Z[j][3]

    return (u, v, w, q), rel_hist


@torch.no_grad()
def matrix_free_fgmres_freq_3d(
    mpm: BatchedMPMBiot3D,
    batch: Dict[str, torch.Tensor],
    neural_precond: LoopedMPMOperator3D | None = None,
    max_iter: int = 30,
    rel_tol: float = 2e-3,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], List[float]]:
    """Single-case (B=1) Complex Matrix-Free Right-Preconditioned FGMRES for 3D Frequency-Domain Biot MPM."""
    assert batch["q_col"].shape[0] == 1, "Complex FGMRES operates on B=1."
    pre = mpm.precompute_batch(batch)
    gates = neural_precond.encode_material(pre["static_feats"]) if neural_precond is not None else None
    q = batch["q_col"].clone()
    u = torch.zeros_like(q)
    v = torch.zeros_like(q)
    w = torch.zeros_like(q)

    r8_0 = pack_complex_4(*mpm.preconditioned_residual(u, v, w, q, batch, pre))
    r_c0 = torch.complex(r8_0[:, 0::2], r8_0[:, 1::2]).reshape(-1)
    beta = float(r_c0.norm().item())
    if beta < 1e-20:
        return (u, v, w, q), [0.0]

    V: List[torch.Tensor] = [r_c0 / beta]
    Z: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    H = np.zeros((max_iter + 1, max_iter), dtype=np.complex128)
    rel_hist = [1.0]

    for j in range(max_iter):
        vc = V[j].view(1, 4, mpm.nz_n, mpm.ny_n, mpm.nx_n)
        vj_8 = torch.stack([
            vc[:, 0].real, vc[:, 0].imag,
            vc[:, 1].real, vc[:, 1].imag,
            vc[:, 2].real, vc[:, 2].imag,
            vc[:, 3].real, vc[:, 3].imag,
        ], dim=1)
        if neural_precond is not None:
            rms = vj_8.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            z8 = rms * neural_precond.apply_vcycle(vj_8 / rms.clamp_min(1e-20), gates)
        else:
            z8 = vj_8
        zu, zv, zw, zq = unpack_complex_4(z8, batch["disp_free"], batch["flu_free"])
        Z.append((zu, zv, zw, zq))

        azu, azv, azw, azq = mpm.apply_operator(zu, zv, zw, zq, batch)
        z0 = torch.zeros_like(azu)
        wu = torch.where(batch["disp_free"], azu / pre["du"], z0)
        wv = torch.where(batch["disp_free"], azv / pre["dv"], z0)
        ww = torch.where(batch["disp_free"], azw / pre["dw"], z0)
        wq = torch.where(batch["flu_free"], azq / pre["dp"], z0)
        w8 = pack_complex_4(wu, wv, ww, wq)
        w_vec = torch.complex(w8[:, 0::2], w8[:, 1::2]).reshape(-1)

        for i in range(j + 1):
            hij = complex(torch.vdot(V[i], w_vec).item())
            H[i, j] = hij
            w_vec = w_vec - hij * V[i]
        h_next = float(w_vec.norm().item())
        H[j + 1, j] = h_next

        e1 = np.zeros(j + 2, dtype=np.complex128)
        e1[0] = beta
        y, _, _, _ = np.linalg.lstsq(H[: j + 2, : j + 1], e1, rcond=None)
        res_est = float(np.linalg.norm(e1 - H[: j + 2, : j + 1] @ y)) / beta
        rel_hist.append(res_est)

        if h_next < 1e-14 or res_est <= rel_tol:
            break
        V.append(w_vec / h_next)

    m = len(Z)
    e1 = np.zeros(m + 1, dtype=np.complex128)
    e1[0] = beta
    y, _, _, _ = np.linalg.lstsq(H[: m + 1, :m], e1, rcond=None)
    for j in range(m):
        yj = complex(y[j])
        u = u + yj * Z[j][0]
        v = v + yj * Z[j][1]
        w = w + yj * Z[j][2]
        q = q + yj * Z[j][3]

    return (u, v, w, q), rel_hist


@torch.no_grad()
def adaptive_hybrid_time_step_3d(
    model: DualLoopMPMOperator3D,
    tmpm: BatchedTimeMPMBiot3D,
    u_n: torch.Tensor,
    v_n: torch.Tensor,
    w_n: torch.Tensor,
    q_n: torch.Tensor,
    fw_next: torch.Tensor,
    bq_n: torch.Tensor,
    qdir_next: torch.Tensor,
    g_mp_n: torch.Tensor,
    case_batch: Dict[str, torch.Tensor],
    rel_tol: float = 3e-3,
    fast_steps: int = 8,
    fgmres_max_iter: int = 30,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adaptive Dual-Loop with automatic Neural-FGMRES escalation for extreme Hard-OOD contrasts.

    1. Runs cheap batched DualLoop 1D-MinRes up to `fast_steps` (handles all ID cases directly!).
    2. Checks exact MPM P2G residual per case; for any extreme-contrast case still above `rel_tol`,
       escalates seamlessly to Matrix-Free Neural-Preconditioned FGMRES using the same V-cycle!
    """
    u, v, w, q, k_used = adaptive_looped_time_step_3d(
        model, tmpm, u_n, v_n, w_n, q_n, fw_next, bq_n, qdir_next, g_mp_n, case_batch,
        rel_tol=rel_tol, max_steps=fast_steps,
    )
    pre = tmpm.precompute_step(case_batch, g_mp_n)
    u0, v0, w0, q0 = make_warm_start_3d(u_n, v_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)
    r0_n = pack_real_4(*tmpm.preconditioned_residual(u0, v0, w0, q0, fw_next, bq_n, g_mp_n, case_batch, pre)).flatten(1).norm(dim=1).clamp_min(1e-20)
    rk_n = pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, case_batch, pre)).flatten(1).norm(dim=1)
    need_fg = (rk_n / r0_n) > (rel_tol * 2.5)

    B = u.shape[0]
    for b in range(B):
        if not bool(need_fg[b].item()):
            continue
        cb1 = {k: val[b : b + 1] for k, val in case_batch.items()}
        (uf, vf, wf, qf), hist = matrix_free_fgmres_time_step_3d(
            tmpm,
            u_n[b : b + 1], v_n[b : b + 1], w_n[b : b + 1], q_n[b : b + 1],
            fw_next[b : b + 1], bq_n[b : b + 1], qdir_next[b : b + 1], g_mp_n[b : b + 1],
            cb1, neural_precond=model, max_iter=fgmres_max_iter, rel_tol=rel_tol,
        )
        u[b], v[b], w[b], q[b] = uf[0], vf[0], wf[0], qf[0]
        k_used[b] = fast_steps + (len(hist) - 1)
    return u, v, w, q, k_used
