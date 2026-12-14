"""Upgraded 3D Neural Operators for Realistic Stretched-Grid Wave-Flume Two-Phase Biot MPM.

Architectural & numerical upgrades:
  - Separate physical roller-BC masks (u_free, v_free, w_free, flu_free)
  - 13 bounded tanh-compressed material/softening/penalty features (OOD-safe)
  - Wider 3-level exact-divisible 3D V-cycle on (16, 12, 32) -> (8, 6, 16) -> (4, 3, 8)
  - Supports differentiable 1D MPM MinRes during training (eliminates train/test mismatch!)
  - Built-in Complex & Real Matrix-Free Neural-Preconditioned FGMRES for machine-precision fallback.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_mpm.models import DISP_SCALE
from looped_mpm.models_3d import (
    BackboneUNet3D,
    ConvBlock3D,
    ModulatedZeroBiasBlock3D,
    pack_complex_4,
    pack_real_4,
)
from realistic_3d.realistic_time_mpm_3d import (
    BatchedRealisticMPM3D,
    BatchedRealisticTimeMPM3D,
)


def unpack_complex_4_roller(x8: torch.Tensor, batch: Dict[str, torch.Tensor]):
    du = torch.complex(x8[:, 0], x8[:, 1]) / DISP_SCALE
    dv = torch.complex(x8[:, 2], x8[:, 3]) / DISP_SCALE
    dw = torch.complex(x8[:, 4], x8[:, 5]) / DISP_SCALE
    dq = torch.complex(x8[:, 6], x8[:, 7])
    z = torch.zeros_like(du)
    return (
        torch.where(batch["u_free"], du, z),
        torch.where(batch["v_free"], dv, z),
        torch.where(batch["w_free"], dw, z),
        torch.where(batch["flu_free"], dq, z),
    )


def unpack_real_4_roller(x4: torch.Tensor, cb: Dict[str, torch.Tensor]):
    z = torch.zeros_like(x4[:, 0])
    return (
        torch.where(cb["u_free"], x4[:, 0] / DISP_SCALE, z),
        torch.where(cb["v_free"], x4[:, 1] / DISP_SCALE, z),
        torch.where(cb["w_free"], x4[:, 2] / DISP_SCALE, z),
        torch.where(cb["flu_free"], x4[:, 3], z),
    )


def make_warm_start_roller_3d(u_n, v_n, w_n, q_n, qdir_next, cb, is_top):
    z = torch.zeros_like(u_n)
    u0 = torch.where(cb["u_free"], u_n, z)
    v0 = torch.where(cb["v_free"], v_n, z)
    w0 = torch.where(cb["w_free"], w_n, z)
    q0 = torch.where(cb["flu_free"], q_n, z)
    q0 = torch.where(is_top.unsqueeze(0), qdir_next, q0)
    return u0, v0, w0, q0


# =============================================================================
# FREQUENCY-DOMAIN 3D OPERATORS
# =============================================================================
class RealisticSinglePassUNet3D(nn.Module):
    """1-pass 3D U-Net baseline (13 static + 2 q_col + 8 step-0 residual = 23 ch)."""

    def __init__(self, base: int = 16):
        super().__init__()
        self.unet = BackboneUNet3D(23, 8, base=base)

    def forward(self, mpm: BatchedRealisticMPM3D, batch: Dict[str, torch.Tensor], pre: Dict[str, torch.Tensor], steps: int = 1):
        q0 = batch["q_col"]
        z0 = torch.zeros_like(q0)
        r0_8 = pack_complex_4(*mpm.preconditioned_residual(z0, z0, z0, q0, batch, pre))
        inp = torch.cat([pre["static_feats"], torch.stack([q0.real, q0.imag], dim=1), r0_8], dim=1)
        du, dv, dw, dq = unpack_complex_4_roller(self.unet(inp), batch)
        return [(du, dv, dw, q0 + dq)]


class RealisticLoopedMPM3D(nn.Module):
    """Upgraded 3D Frequency-Domain Zero-Bias Modulated V-Cycle + Differentiable 1D MinRes."""

    def __init__(self, base: int = 14):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 3
        self.m1 = ConvBlock3D(13, c1)
        self.m2 = ConvBlock3D(c1, c2)
        self.m3 = ConvBlock3D(c2, c3)

        self.g_e1 = nn.Conv3d(c1, 2 * c1, 1)
        self.g_e2 = nn.Conv3d(c2, 2 * c2, 1)
        self.g_b1 = nn.Conv3d(c3, 2 * c3, 1)
        self.g_b2 = nn.Conv3d(c3, 2 * c3, 1)
        self.g_d2 = nn.Conv3d(c2, 2 * c2, 1)
        self.g_d1 = nn.Conv3d(c1, 2 * c1, 1)

        self.e1 = ModulatedZeroBiasBlock3D(8, c1)
        self.e2 = ModulatedZeroBiasBlock3D(c1, c2)
        self.bot1 = ModulatedZeroBiasBlock3D(c2, c3)
        self.bot2 = ModulatedZeroBiasBlock3D(c3, c3)
        self.d2 = ModulatedZeroBiasBlock3D(c3 + c2, c2)
        self.d1 = ModulatedZeroBiasBlock3D(c2 + c1, c1)
        self.head = nn.Conv3d(c1, 8, 1, bias=False)
        nn.init.zeros_(self.head.weight)
        self.jacobi_skip = nn.Parameter(torch.tensor(0.55))

    def encode_material(self, static_feats: torch.Tensor):
        f1 = self.m1(static_feats)
        f2 = self.m2(F.avg_pool3d(f1, 2))
        f3 = self.m3(F.avg_pool3d(f2, 2))
        return (
            self.g_e1(f1).chunk(2, dim=1),
            self.g_e2(f2).chunk(2, dim=1),
            self.g_b1(f3).chunk(2, dim=1),
            self.g_b2(f3).chunk(2, dim=1),
            self.g_d2(f2).chunk(2, dim=1),
            self.g_d1(f1).chunk(2, dim=1),
        )

    def apply_vcycle(self, r8: torch.Tensor, gates) -> torch.Tensor:
        (ge1a, ge1b), (ge2a, ge2b), (gb1a, gb1b), (gb2a, gb2b), (gd2a, gd2b), (gd1a, gd1b) = gates
        z1 = self.e1(r8, ge1a, ge1b)
        z2 = self.e2(F.avg_pool3d(z1, 2), ge2a, ge2b)
        zb = self.bot2(self.bot1(F.avg_pool3d(z2, 2), gb1a, gb1b), gb2a, gb2b)
        u2 = self.d2(torch.cat([F.interpolate(zb, size=z2.shape[-3:], mode="trilinear", align_corners=False), z2], dim=1), gd2a, gd2b)
        u1 = self.d1(torch.cat([F.interpolate(u2, size=z1.shape[-3:], mode="trilinear", align_corners=False), z1], dim=1), gd1a, gd1b)
        return self.jacobi_skip * r8 + self.head(u1)

    def forward(
        self,
        mpm: BatchedRealisticMPM3D,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
        steps: int = 4,
        detach_before: int = 0,
        use_minres_step: bool = True,
    ):
        gates = self.encode_material(pre["static_feats"])
        q = batch["q_col"]
        u = torch.zeros_like(q); v = torch.zeros_like(q); w = torch.zeros_like(q)
        traj = []
        for k in range(steps):
            if detach_before > 0 and k == detach_before:
                u, v, w, q = u.detach(), v.detach(), w.detach(), q.detach()
            r8 = pack_complex_4(*mpm.preconditioned_residual(u, v, w, q, batch, pre))
            rms = r8.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            step8 = rms * self.apply_vcycle(r8 / rms.clamp_min(1e-20), gates)
            du, dv, dw, dq = unpack_complex_4_roller(step8, batch)
            if use_minres_step:
                azu, azv, azw, azq = mpm.apply_operator(du, dv, dw, dq, batch)
                z0 = torch.zeros_like(azu)
                zu = torch.where(batch["u_free"], azu / pre["du"], z0)
                zv = torch.where(batch["v_free"], azv / pre["dv"], z0)
                zw = torch.where(batch["w_free"], azw / pre["dw"], z0)
                zq = torch.where(batch["flu_free"], azq / pre["dp"], z0)
                z8 = pack_complex_4(zu, zv, zw, zq)
                r_c = torch.complex(r8[:, 0::2], r8[:, 1::2])
                z_c = torch.complex(z8[:, 0::2], z8[:, 1::2])
                num = (z_c.conj() * r_c).sum(dim=(1, 2, 3, 4))
                den = (z_c.conj() * z_c).real.sum(dim=(1, 2, 3, 4)).clamp_min(1e-24)
                alpha = (num / den).view(-1, 1, 1, 1)
                du, dv, dw, dq = alpha * du, alpha * dv, alpha * dw, alpha * dq
            u, v, w, q = u + du, v + dv, w + dw, q + dq
            traj.append((u, v, w, q))
        return traj


# =============================================================================
# TIME-DOMAIN 3D OPERATORS
# =============================================================================
class RealisticAutoregressive3D(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        self.unet = BackboneUNet3D(19, 4, base=base)  # 13 static + 4 state + 2 BC

    def step_predict(self, tmpm, u_n, v_n, w_n, q_n, fw_next, qdir_next, static_pre, cb):
        u0, v0, w0, q0 = make_warm_start_roller_3d(u_n, v_n, w_n, q_n, qdir_next, cb, tmpm.is_top)
        inp = torch.cat([static_pre["step_feats"], pack_real_4(u0, v0, w0, q0), torch.stack([qdir_next, fw_next * 10.0], dim=1)], dim=1)
        du, dv, dw, dq = unpack_real_4_roller(self.unet(inp), cb)
        return u0 + du, v0 + dv, w0 + dw, q0 + dq


class RealisticSinglePassImp3D(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        self.unet = BackboneUNet3D(21, 4, base=base)  # 13 step_feats + 4 state + 4 residual

    def solve_step(self, tmpm, u_n, v_n, w_n, q_n, fw_next, bq_n, qdir_next, g_mp_n, cb, pre=None, a_bdf: float = 1.5):
        if pre is None:
            pre = tmpm.precompute_step(cb, g_mp_n, a_bdf=a_bdf)
        u0, v0, w0, q0 = make_warm_start_roller_3d(u_n, v_n, w_n, q_n, qdir_next, cb, tmpm.is_top)
        r0 = pack_real_4(*tmpm.preconditioned_residual(u0, v0, w0, q0, fw_next, bq_n, g_mp_n, cb, pre))
        inp = torch.cat([pre["step_feats"], pack_real_4(u0, v0, w0, q0), r0], dim=1)
        du, dv, dw, dq = unpack_real_4_roller(self.unet(inp), cb)
        return [(u0 + du, v0 + dv, w0 + dw, q0 + dq)]


class RealisticDualLoopMPM3D(nn.Module):
    """Upgraded 3D Dual-Loop Time-Domain Implicit Two-Phase MPM Operator."""

    def __init__(self, base: int = 14):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 3
        self.m1 = ConvBlock3D(13, c1)
        self.m2 = ConvBlock3D(c1, c2)
        self.m3 = ConvBlock3D(c2, c3)

        self.g_e1 = nn.Conv3d(c1, 2 * c1, 1)
        self.g_e2 = nn.Conv3d(c2, 2 * c2, 1)
        self.g_b1 = nn.Conv3d(c3, 2 * c3, 1)
        self.g_b2 = nn.Conv3d(c3, 2 * c3, 1)
        self.g_d2 = nn.Conv3d(c2, 2 * c2, 1)
        self.g_d1 = nn.Conv3d(c1, 2 * c1, 1)

        self.e1 = ModulatedZeroBiasBlock3D(4, c1)
        self.e2 = ModulatedZeroBiasBlock3D(c1, c2)
        self.bot1 = ModulatedZeroBiasBlock3D(c2, c3)
        self.bot2 = ModulatedZeroBiasBlock3D(c3, c3)
        self.d2 = ModulatedZeroBiasBlock3D(c3 + c2, c2)
        self.d1 = ModulatedZeroBiasBlock3D(c2 + c1, c1)
        self.head = nn.Conv3d(c1, 4, 1, bias=False)
        nn.init.zeros_(self.head.weight)
        self.jacobi_skip = nn.Parameter(torch.tensor(0.60))

    def encode_step_context(self, step_feats: torch.Tensor):
        f1 = self.m1(step_feats)
        f2 = self.m2(F.avg_pool3d(f1, 2))
        f3 = self.m3(F.avg_pool3d(f2, 2))
        return (
            self.g_e1(f1).chunk(2, dim=1),
            self.g_e2(f2).chunk(2, dim=1),
            self.g_b1(f3).chunk(2, dim=1),
            self.g_b2(f3).chunk(2, dim=1),
            self.g_d2(f2).chunk(2, dim=1),
            self.g_d1(f1).chunk(2, dim=1),
        )

    def apply_vcycle(self, r4: torch.Tensor, gates) -> torch.Tensor:
        (ge1a, ge1b), (ge2a, ge2b), (gb1a, gb1b), (gb2a, gb2b), (gd2a, gd2b), (gd1a, gd1b) = gates
        z1 = self.e1(r4, ge1a, ge1b)
        z2 = self.e2(F.avg_pool3d(z1, 2), ge2a, ge2b)
        zb = self.bot2(self.bot1(F.avg_pool3d(z2, 2), gb1a, gb1b), gb2a, gb2b)
        u2 = self.d2(torch.cat([F.interpolate(zb, size=z2.shape[-3:], mode="trilinear", align_corners=False), z2], dim=1), gd2a, gd2b)
        u1 = self.d1(torch.cat([F.interpolate(u2, size=z1.shape[-3:], mode="trilinear", align_corners=False), z1], dim=1), gd1a, gd1b)
        return self.jacobi_skip * r4 + self.head(u1)

    def solve_step(
        self,
        tmpm: BatchedRealisticTimeMPM3D,
        u_n, v_n, w_n, q_n, fw_next, bq_n, qdir_next, g_mp_n, cb,
        pre=None, steps: int = 4, detach_before: int = 0, use_minres_step: bool = True, a_bdf: float = 1.5,
    ):
        if pre is None:
            pre = tmpm.precompute_step(cb, g_mp_n, a_bdf=a_bdf)
        a_eff = float(pre.get("a_bdf", a_bdf))
        gates = self.encode_step_context(pre["step_feats"])
        u, v, w, q = make_warm_start_roller_3d(u_n, v_n, w_n, q_n, qdir_next, cb, tmpm.is_top)
        traj = []
        for k in range(steps):
            if detach_before > 0 and k == detach_before:
                u, v, w, q = u.detach(), v.detach(), w.detach(), q.detach()
            r4 = pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, cb, pre))
            rms = r4.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            step4 = rms * self.apply_vcycle(r4 / rms.clamp_min(1e-20), gates)
            du, dv, dw, dq = unpack_real_4_roller(step4, cb)
            if use_minres_step:
                azu, azv, azw, azq = tmpm.apply_operator(du, dv, dw, dq, g_mp_n, cb, a_bdf=a_eff)
                z0 = torch.zeros_like(azu)
                zu = torch.where(cb["u_free"], azu / pre["du"], z0)
                zv = torch.where(cb["v_free"], azv / pre["dv"], z0)
                zw = torch.where(cb["w_free"], azw / pre["dw"], z0)
                zq = torch.where(cb["flu_free"], azq / pre["dp"], z0)
                z4 = pack_real_4(zu, zv, zw, zq)
                num = (z4 * r4).sum(dim=(1, 2, 3, 4))
                den = z4.square().sum(dim=(1, 2, 3, 4)).clamp_min(1e-24)
                alpha = (num / den).view(-1, 1, 1, 1)
                du, dv, dw, dq = alpha * du, alpha * dv, alpha * dw, alpha * dq
            u, v, w, q = u + du, v + dv, w + dw, q + dq
            traj.append((u, v, w, q))
        return traj


# =============================================================================
# MATRIX-FREE NEURAL-PRECONDITIONED FGMRES HELPERS (FREQ + TIME)
# =============================================================================
@torch.no_grad()
def realistic_fgmres_freq_3d(
    mpm: BatchedRealisticMPM3D,
    batch: Dict[str, torch.Tensor],
    neural_precond: RealisticLoopedMPM3D | None = None,
    max_iter: int = 24,
    rel_tol: float = 2e-3,
):
    assert batch["q_col"].shape[0] == 1
    pre = mpm.precompute_batch(batch)
    gates = neural_precond.encode_material(pre["static_feats"]) if neural_precond is not None else None
    q = batch["q_col"].clone()
    u = torch.zeros_like(q); v = torch.zeros_like(q); w = torch.zeros_like(q)

    r8_0 = pack_complex_4(*mpm.preconditioned_residual(u, v, w, q, batch, pre))
    r_c0 = torch.complex(r8_0[:, 0::2], r8_0[:, 1::2]).reshape(-1)
    beta = float(r_c0.norm().item())
    if beta < 1e-20:
        return (u, v, w, q), [0.0]

    V = [r_c0 / beta]; Z = []
    H = np.zeros((max_iter + 1, max_iter), dtype=np.complex128)
    rel_hist = [1.0]
    for j in range(max_iter):
        vc = V[j].view(1, 4, mpm.nz_n, mpm.ny_n, mpm.nx_n)
        vj_8 = torch.stack([vc[:, 0].real, vc[:, 0].imag, vc[:, 1].real, vc[:, 1].imag,
                            vc[:, 2].real, vc[:, 2].imag, vc[:, 3].real, vc[:, 3].imag], dim=1)
        if neural_precond is not None:
            rms = vj_8.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            z8 = rms * neural_precond.apply_vcycle(vj_8 / rms.clamp_min(1e-20), gates)
        else:
            z8 = vj_8
        zu, zv, zw, zq = unpack_complex_4_roller(z8, batch)
        Z.append((zu, zv, zw, zq))

        azu, azv, azw, azq = mpm.apply_operator(zu, zv, zw, zq, batch)
        z0 = torch.zeros_like(azu)
        w8 = pack_complex_4(
            torch.where(batch["u_free"], azu / pre["du"], z0),
            torch.where(batch["v_free"], azv / pre["dv"], z0),
            torch.where(batch["w_free"], azw / pre["dw"], z0),
            torch.where(batch["flu_free"], azq / pre["dp"], z0),
        )
        w_vec = torch.complex(w8[:, 0::2], w8[:, 1::2]).reshape(-1)
        for i in range(j + 1):
            hij = complex(torch.vdot(V[i], w_vec).item())
            H[i, j] = hij
            w_vec = w_vec - hij * V[i]
        h_next = float(w_vec.norm().item())
        H[j + 1, j] = h_next
        e1 = np.zeros(j + 2, dtype=np.complex128); e1[0] = beta
        y, _, _, _ = np.linalg.lstsq(H[: j + 2, : j + 1], e1, rcond=None)
        res_est = float(np.linalg.norm(e1 - H[: j + 2, : j + 1] @ y)) / beta
        rel_hist.append(res_est)
        if h_next < 1e-14 or res_est <= rel_tol:
            break
        V.append(w_vec / h_next)

    m = len(Z)
    e1 = np.zeros(m + 1, dtype=np.complex128); e1[0] = beta
    y, _, _, _ = np.linalg.lstsq(H[: m + 1, :m], e1, rcond=None)
    for j in range(m):
        yj = complex(y[j])
        u = u + yj * Z[j][0]; v = v + yj * Z[j][1]; w = w + yj * Z[j][2]; q = q + yj * Z[j][3]
    return (u, v, w, q), rel_hist


@torch.no_grad()
def realistic_fgmres_time_3d(
    tmpm: BatchedRealisticTimeMPM3D,
    u_n, v_n, w_n, q_n, fw_next, bq_n, qdir_next, g_mp_n, cb,
    neural_precond: RealisticDualLoopMPM3D | None = None,
    max_iter: int = 24,
    rel_tol: float = 2e-3,
    a_bdf: float = 1.5,
):
    assert u_n.shape[0] == 1
    pre = tmpm.precompute_step(cb, g_mp_n, a_bdf=a_bdf)
    gates = neural_precond.encode_step_context(pre["step_feats"]) if neural_precond is not None else None
    u, v, w, q = make_warm_start_roller_3d(u_n, v_n, w_n, q_n, qdir_next, cb, tmpm.is_top)

    r4_0 = pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, cb, pre))
    v0 = r4_0.reshape(-1)
    beta = float(v0.norm().item())
    if beta < 1e-20:
        return (u, v, w, q), [0.0]

    V = [v0 / beta]; Z = []
    H = np.zeros((max_iter + 1, max_iter), dtype=np.float64)
    rel_hist = [1.0]
    for j in range(max_iter):
        vj_4 = V[j].view_as(r4_0)
        if neural_precond is not None:
            rms = vj_4.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            z4 = rms * neural_precond.apply_vcycle(vj_4 / rms.clamp_min(1e-20), gates)
        else:
            z4 = vj_4
        zu, zv, zw, zq = unpack_real_4_roller(z4, cb)
        Z.append((zu, zv, zw, zq))

        azu, azv, azw, azq = tmpm.apply_operator(zu, zv, zw, zq, g_mp_n, cb, a_bdf=a_bdf)
        z0 = torch.zeros_like(azu)
        w_vec = pack_real_4(
            torch.where(cb["u_free"], azu / pre["du"], z0),
            torch.where(cb["v_free"], azv / pre["dv"], z0),
            torch.where(cb["w_free"], azw / pre["dw"], z0),
            torch.where(cb["flu_free"], azq / pre["dp"], z0),
        ).reshape(-1)
        for i in range(j + 1):
            hij = float(torch.dot(w_vec, V[i]).item())
            H[i, j] = hij
            w_vec = w_vec - hij * V[i]
        h_next = float(w_vec.norm().item())
        H[j + 1, j] = h_next
        e1 = np.zeros(j + 2, dtype=np.float64); e1[0] = beta
        y, _, _, _ = np.linalg.lstsq(H[: j + 2, : j + 1], e1, rcond=None)
        res_est = float(np.linalg.norm(e1 - H[: j + 2, : j + 1] @ y)) / beta
        rel_hist.append(res_est)
        if h_next < 1e-14 or res_est <= rel_tol:
            break
        V.append(w_vec / h_next)

    m = len(Z)
    e1 = np.zeros(m + 1, dtype=np.float64); e1[0] = beta
    y, _, _, _ = np.linalg.lstsq(H[: m + 1, :m], e1, rcond=None)
    for j in range(m):
        yj = float(y[j])
        u = u + yj * Z[j][0]; v = v + yj * Z[j][1]; w = w + yj * Z[j][2]; q = q + yj * Z[j][3]
    return (u, v, w, q), rel_hist


@torch.no_grad()
def batched_krylov_freq_3d(
    mpm: BatchedRealisticMPM3D,
    batch: Dict[str, torch.Tensor],
    pre: Dict[str, torch.Tensor],
    model: RealisticLoopedMPM3D,
    steps: int = 12,
):
    """Same-budget K-step Batched Matrix-Free Neural-Preconditioned FGMRES(K) on GPU.

    Uses the EXACT same K calls to `apply_vcycle` and `apply_operator` as K-step 1D MinRes,
    but finds the provably optimal linear combination over all K neural Krylov directions!
    """
    gates = model.encode_material(pre["static_feats"])
    q = batch["q_col"].clone()
    u = torch.zeros_like(q); v = torch.zeros_like(q); w = torch.zeros_like(q)
    B = q.shape[0]
    dev = q.device

    r8_0 = pack_complex_4(*mpm.preconditioned_residual(u, v, w, q, batch, pre))
    r_c0 = torch.complex(r8_0[:, 0::2], r8_0[:, 1::2]).reshape(B, -1)
    beta = r_c0.norm(dim=1)  # [B]
    V = [r_c0 / beta.clamp_min(1e-20).unsqueeze(1)]  # list of [B, N_c]
    Z = []
    H = torch.zeros((B, steps + 1, steps), dtype=torch.complex128, device=dev)

    for j in range(steps):
        vc = V[j].view(B, 4, mpm.nz_n, mpm.ny_n, mpm.nx_n)
        vj_8 = torch.stack([
            vc[:, 0].real, vc[:, 0].imag, vc[:, 1].real, vc[:, 1].imag,
            vc[:, 2].real, vc[:, 2].imag, vc[:, 3].real, vc[:, 3].imag,
        ], dim=1)
        rms = vj_8.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
        z8 = rms * model.apply_vcycle(vj_8 / rms.clamp_min(1e-20), gates)
        zu, zv, zw, zq = unpack_complex_4_roller(z8, batch)
        Z.append((zu, zv, zw, zq))

        azu, azv, azw, azq = mpm.apply_operator(zu, zv, zw, zq, batch)
        z0 = torch.zeros_like(azu)
        w8 = pack_complex_4(
            torch.where(batch["u_free"], azu / pre["du"], z0),
            torch.where(batch["v_free"], azv / pre["dv"], z0),
            torch.where(batch["w_free"], azw / pre["dw"], z0),
            torch.where(batch["flu_free"], azq / pre["dp"], z0),
        )
        w_vec = torch.complex(w8[:, 0::2], w8[:, 1::2]).reshape(B, -1)
        for i in range(j + 1):
            hij = (V[i].conj() * w_vec).sum(dim=1)  # [B]
            H[:, i, j] = hij.to(torch.complex128)
            w_vec = w_vec - hij.unsqueeze(1) * V[i]
        h_next = w_vec.norm(dim=1)
        H[:, j + 1, j] = h_next.to(torch.complex128)
        V.append(w_vec / h_next.clamp_min(1e-20).unsqueeze(1))

    e1 = torch.zeros((B, steps + 1, 1), dtype=torch.complex128, device=dev)
    e1[:, 0, 0] = beta.to(torch.complex128)
    y = torch.linalg.lstsq(H, e1).solution.squeeze(-1).to(torch.complex64)  # [B, steps]
    for j in range(steps):
        yj = y[:, j].view(B, 1, 1, 1)
        u = u + yj * Z[j][0]; v = v + yj * Z[j][1]; w = w + yj * Z[j][2]; q = q + yj * Z[j][3]
    return u, v, w, q


@torch.no_grad()
def batched_krylov_time_3d(
    tmpm: BatchedRealisticTimeMPM3D,
    u_n, v_n, w_n, q_n, fw_next, bq_n, qdir_next, g_mp_n, cb,
    model: RealisticDualLoopMPM3D,
    pre=None,
    steps: int = 8,
    a_bdf: float = 1.5,
):
    """Same-budget K-step Batched Matrix-Free Real Neural-Preconditioned FGMRES(K) on GPU."""
    if pre is None:
        pre = tmpm.precompute_step(cb, g_mp_n, a_bdf=a_bdf)
    a_eff = float(pre.get("a_bdf", a_bdf))
    gates = model.encode_step_context(pre["step_feats"])
    u, v, w, q = make_warm_start_roller_3d(u_n, v_n, w_n, q_n, qdir_next, cb, tmpm.is_top)
    B = u.shape[0]
    dev = u.device

    r4_0 = pack_real_4(*tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, cb, pre))
    v0 = r4_0.reshape(B, -1)
    beta = v0.norm(dim=1)
    V = [v0 / beta.clamp_min(1e-20).unsqueeze(1)]
    Z = []
    H = torch.zeros((B, steps + 1, steps), dtype=torch.float64, device=dev)

    for j in range(steps):
        vj_4 = V[j].view_as(r4_0)
        rms = vj_4.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
        z4 = rms * model.apply_vcycle(vj_4 / rms.clamp_min(1e-20), gates)
        zu, zv, zw, zq = unpack_real_4_roller(z4, cb)
        Z.append((zu, zv, zw, zq))

        azu, azv, azw, azq = tmpm.apply_operator(zu, zv, zw, zq, g_mp_n, cb, a_bdf=a_eff)
        z0 = torch.zeros_like(azu)
        w_vec = pack_real_4(
            torch.where(cb["u_free"], azu / pre["du"], z0),
            torch.where(cb["v_free"], azv / pre["dv"], z0),
            torch.where(cb["w_free"], azw / pre["dw"], z0),
            torch.where(cb["flu_free"], azq / pre["dp"], z0),
        ).reshape(B, -1)
        for i in range(j + 1):
            hij = (V[i] * w_vec).sum(dim=1)
            H[:, i, j] = hij.to(torch.float64)
            w_vec = w_vec - hij.unsqueeze(1) * V[i]
        h_next = w_vec.norm(dim=1)
        H[:, j + 1, j] = h_next.to(torch.float64)
        V.append(w_vec / h_next.clamp_min(1e-20).unsqueeze(1))

    e1 = torch.zeros((B, steps + 1, 1), dtype=torch.float64, device=dev)
    e1[:, 0, 0] = beta.to(torch.float64)
    y = torch.linalg.lstsq(H, e1).solution.squeeze(-1).to(torch.float32)  # [B, steps]
    for j in range(steps):
        yj = y[:, j].view(B, 1, 1, 1)
        u = u + yj * Z[j][0]; v = v + yj * Z[j][1]; w = w + yj * Z[j][2]; q = q + yj * Z[j][3]
    return u, v, w, q
