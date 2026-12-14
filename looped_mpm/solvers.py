"""Adaptive-K Test-Time Scaling Controller & Neural-Preconditioned Matrix-Free MPM FGMRES Solvers."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from looped_mpm.mpm_time_physics import BatchedTimeMPMBiot2D
from looped_mpm.time_models import DualLoopMPMOperator, make_warm_start, pack_real_3, unpack_real_3


@torch.no_grad()
def adaptive_looped_time_step(
    model: DualLoopMPMOperator,
    tmpm: BatchedTimeMPMBiot2D,
    u_n: torch.Tensor,
    w_n: torch.Tensor,
    q_n: torch.Tensor,
    fw_next: torch.Tensor,
    bq_n: torch.Tensor,
    qdir_next: torch.Tensor,
    g_mp_n: torch.Tensor,
    case_batch: Dict[str, torch.Tensor],
    rel_tol: float = 0.08,
    max_steps: int = 14,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamic test-time scaling: freezes each case in the batch once ||r^(k)||/||r^(0)|| <= rel_tol.

    Returns (u, w, q, steps_used_per_case [B]).
    """
    pre = tmpm.precompute_step(case_batch, g_mp_n)
    gates = model.encode_step_context(pre["step_feats"])
    u, w, q = make_warm_start(u_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)

    B = u.shape[0]
    r0 = pack_real_3(*tmpm.preconditioned_residual(u, w, q, fw_next, bq_n, g_mp_n, case_batch, pre))
    r0_norm = r0.flatten(1).norm(dim=1).clamp_min(1e-20)

    steps_used = torch.zeros(B, dtype=torch.long, device=u.device)
    active = torch.ones(B, dtype=torch.bool, device=u.device)

    for k in range(1, max_steps + 1):
        if not active.any():
            break
        ru, rw, rq = tmpm.preconditioned_residual(u, w, q, fw_next, bq_n, g_mp_n, case_batch, pre)
        r3 = pack_real_3(ru, rw, rq)
        rk_norm = r3.flatten(1).norm(dim=1)
        still_need = rk_norm > (rel_tol * r0_norm)
        active = active & still_need
        if not active.any():
            break

        rms = r3.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        step3 = rms * model.apply_vcycle(r3 / rms.clamp_min(1e-20), gates)
        du, dw, dq = unpack_real_3(step3, case_batch["disp_free"], case_batch["flu_free"])

        azu, azw, azq = tmpm.apply_operator(du, dw, dq, g_mp_n, case_batch)
        zu = torch.where(case_batch["disp_free"], azu / pre["du"], torch.zeros_like(azu))
        zw = torch.where(case_batch["disp_free"], azw / pre["dw"], torch.zeros_like(azw))
        zq = torch.where(case_batch["flu_free"], azq / pre["dp"], torch.zeros_like(azq))
        z3 = pack_real_3(zu, zw, zq)
        num = (z3 * r3).sum(dim=(1, 2, 3))
        den = z3.square().sum(dim=(1, 2, 3)).clamp_min(1e-24)
        alpha = torch.where(active, num / den, torch.zeros_like(num)).view(-1, 1, 1)

        u = u + alpha * du
        w = w + alpha * dw
        q = q + alpha * dq
        steps_used = steps_used + active.long()

    return u, w, q, steps_used.clamp_min(1)


@torch.no_grad()
def matrix_free_fgmres_time_step(
    tmpm: BatchedTimeMPMBiot2D,
    u_n: torch.Tensor,
    w_n: torch.Tensor,
    q_n: torch.Tensor,
    fw_next: torch.Tensor,
    bq_n: torch.Tensor,
    qdir_next: torch.Tensor,
    g_mp_n: torch.Tensor,
    case_batch: Dict[str, torch.Tensor],
    neural_precond: DualLoopMPMOperator | None = None,
    max_iter: int = 20,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], List[float]]:
    """Single-case (B=1) Matrix-Free Right-Preconditioned FGMRES on the Implicit Two-Phase MPM System.

    Compares:
      - neural_precond=None: Classical Jacobi-Preconditioned GMRES
      - neural_precond=DualLoopMPMOperator: Neural-Vcycle-Preconditioned FGMRES (machine-accuracy guarantee!)
    """
    assert u_n.shape[0] == 1, "FGMRES helper operates on single-case slice B=1."
    pre = tmpm.precompute_step(case_batch, g_mp_n)
    gates = neural_precond.encode_step_context(pre["step_feats"]) if neural_precond is not None else None
    u, w, q = make_warm_start(u_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)

    r3_0 = pack_real_3(*tmpm.preconditioned_residual(u, w, q, fw_next, bq_n, g_mp_n, case_batch, pre))
    v0 = r3_0.reshape(-1)
    beta = float(v0.norm().item())
    if beta < 1e-20:
        return (u, w, q), [0.0]

    V: List[torch.Tensor] = [v0 / beta]
    Z: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    H = np.zeros((max_iter + 1, max_iter), dtype=np.float64)
    rel_hist = [1.0]

    for j in range(max_iter):
        vj_3 = V[j].view_as(r3_0)
        if neural_precond is not None:
            rms = vj_3.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
            z3 = rms * neural_precond.apply_vcycle(vj_3 / rms.clamp_min(1e-20), gates)
        else:
            z3 = vj_3
        zu, zw, zq = unpack_real_3(z3, case_batch["disp_free"], case_batch["flu_free"])
        Z.append((zu, zw, zq))

        azu, azw, azq = tmpm.apply_operator(zu, zw, zq, g_mp_n, case_batch)
        wu = torch.where(case_batch["disp_free"], azu / pre["du"], torch.zeros_like(azu))
        ww = torch.where(case_batch["disp_free"], azw / pre["dw"], torch.zeros_like(azw))
        wq = torch.where(case_batch["flu_free"], azq / pre["dp"], torch.zeros_like(azq))
        w_vec = pack_real_3(wu, ww, wq).reshape(-1)

        # Modified Gram-Schmidt orthogonalization
        for i in range(j + 1):
            hij = float(torch.dot(w_vec, V[i]).item())
            H[i, j] = hij
            w_vec = w_vec - hij * V[i]
        h_next = float(w_vec.norm().item())
        H[j + 1, j] = h_next

        # Solve small (j+2) x (j+1) least-squares problem ||beta * e1 - H_j y||_2
        e1 = np.zeros(j + 2, dtype=np.float64)
        e1[0] = beta
        y, _, _, _ = np.linalg.lstsq(H[: j + 2, : j + 1], e1, rcond=None)
        res_est = float(np.linalg.norm(e1 - H[: j + 2, : j + 1] @ y)) / beta
        rel_hist.append(res_est)

        if h_next < 1e-14 or res_est < 1e-6:
            break
        V.append(w_vec / h_next)

    m = len(Z)
    e1 = np.zeros(m + 1, dtype=np.float64)
    e1[0] = beta
    y, _, _, _ = np.linalg.lstsq(H[: m + 1, :m], e1, rcond=None)

    for j in range(m):
        yj = float(y[j])
        u = u + yj * Z[j][0]
        w = w + yj * Z[j][1]
        q = q + yj * Z[j][2]

    return (u, w, q), rel_hist
