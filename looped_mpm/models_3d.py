"""3D Neural Operator Architectures on the 3D H8 MPM Background Grid (Nz, Ny, Nx):

Frequency-Domain (complex 4-DOF -> 8 real channels):
  1. SinglePassUNet3D:  1-pass 3D U-Net (1x and 4x parameter budgets)
  2. NaiveLoopedUNet3D: Weight-tied state-feedback 3D loop WITHOUT MPM P2G residual
  3. LoopedMPMOperator3D: Material-modulated zero-bias 3D Multigrid V-cycle + 1D MPM MinRes

Time-Domain (real 4-DOF -> 4 real channels):
  4. AutoregressiveMPMUNet3D: Black-box 3D explicit state rollout (NeuralMPM-style)
  5. SinglePassImplicitUNet3D: Outer 3D particle liquefaction loop + 1-pass implicit U-Net
  6. DualLoopMPMOperator3D: Outer 3D particle liquefaction loop + Inner zero-bias 3D V-cycle + 1D MinRes
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_mpm.models import DISP_SCALE
from looped_mpm.mpm_3d_physics import BatchedMPMBiot3D
from looped_mpm.mpm_3d_time_physics import BatchedTimeMPMBiot3D


def pack_complex_4(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Pack complex (u, v, w, q) [B, D, H, W] -> real 8-channel [B, 8, D, H, W]."""
    return torch.stack([
        u.real * DISP_SCALE, u.imag * DISP_SCALE,
        v.real * DISP_SCALE, v.imag * DISP_SCALE,
        w.real * DISP_SCALE, w.imag * DISP_SCALE,
        q.real, q.imag,
    ], dim=1)


def unpack_complex_4(
    x8: torch.Tensor,
    disp_free: torch.Tensor,
    flu_free: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 8-channel real update -> BC-masked complex (du, dv, dw, dq) [B, D, H, W]."""
    du = torch.complex(x8[:, 0], x8[:, 1]) / DISP_SCALE
    dv = torch.complex(x8[:, 2], x8[:, 3]) / DISP_SCALE
    dw = torch.complex(x8[:, 4], x8[:, 5]) / DISP_SCALE
    dq = torch.complex(x8[:, 6], x8[:, 7])
    z = torch.zeros_like(du)
    return (
        torch.where(disp_free, du, z),
        torch.where(disp_free, dv, z),
        torch.where(disp_free, dw, z),
        torch.where(flu_free, dq, z),
    )


def pack_real_4(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Pack real (u, v, w, q) [B, D, H, W] -> [B, 4, D, H, W] with DISP_SCALE on displacements."""
    return torch.stack([u * DISP_SCALE, v * DISP_SCALE, w * DISP_SCALE, q], dim=1)


def unpack_real_4(
    x4: torch.Tensor,
    disp_free: torch.Tensor,
    flu_free: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 4-channel real update -> BC-masked (du, dv, dw, dq) [B, D, H, W]."""
    z = torch.zeros_like(x4[:, 0])
    return (
        torch.where(disp_free, x4[:, 0] / DISP_SCALE, z),
        torch.where(disp_free, x4[:, 1] / DISP_SCALE, z),
        torch.where(disp_free, x4[:, 2] / DISP_SCALE, z),
        torch.where(flu_free, x4[:, 3], z),
    )


def make_warm_start_3d(
    u_n: torch.Tensor,
    v_n: torch.Tensor,
    w_n: torch.Tensor,
    q_n: torch.Tensor,
    qdir_next: torch.Tensor,
    case_batch: Dict[str, torch.Tensor],
    is_top: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct warm-start 3D nodal state X^(0) satisfying exact Dirichlet BCs."""
    z = torch.zeros_like(u_n)
    u0 = torch.where(case_batch["disp_free"], u_n, z)
    v0 = torch.where(case_batch["disp_free"], v_n, z)
    w0 = torch.where(case_batch["disp_free"], w_n, z)
    q0 = torch.where(case_batch["flu_free"], q_n, z)
    q0 = torch.where(is_top.unsqueeze(0), qdir_next, q0)
    return u0, v0, w0, q0


class ConvBlock3D(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        groups = min(8, c_out)
        while c_out % groups != 0:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(groups, c_out),
            nn.SiLU(inplace=True),
            nn.Conv3d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(groups, c_out),
            nn.SiLU(inplace=True),
        )
        self.skip = nn.Conv3d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class BackboneUNet3D(nn.Module):
    """3-level exact-divisible 3D U-Net on (16, 12, 24) -> (8, 6, 12) -> (4, 3, 6) MPM grid."""

    def __init__(self, c_in: int, c_out: int, base: int = 12):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 3
        self.enc1 = ConvBlock3D(c_in, c1)
        self.enc2 = ConvBlock3D(c1, c2)
        self.bot1 = ConvBlock3D(c2, c3)
        self.bot2 = ConvBlock3D(c3, c3)
        self.dec2 = ConvBlock3D(c3 + c2, c2)
        self.dec1 = ConvBlock3D(c2 + c1, c1)
        self.head = nn.Conv3d(c1, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool3d(e1, 2))
        b = self.bot2(self.bot1(F.avg_pool3d(e2, 2)))
        d2 = self.dec2(torch.cat([F.interpolate(b, size=e2.shape[-3:], mode="trilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-3:], mode="trilinear", align_corners=False), e1], dim=1))
        return self.head(d1)


class ModulatedZeroBiasBlock3D(nn.Module):
    """Strictly linear in residual x (zero bias, no nonlinear activation on x),
    richly nonlinear in 3D material/softening modulation gates (g1, g2).
    Guarantees F(0; Mat) == 0 and F(c * r; Mat) == c * F(r; Mat) identically in 3D!
    """

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, c_out, 3, padding=1, bias=False)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, padding=1, bias=False)
        self.skip = nn.Conv3d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x) * (1.0 + torch.tanh(g1))
        h = self.conv2(h) * (1.0 + torch.tanh(g2))
        return 0.5 * h + self.skip(x)


# =============================================================================
# 3D FREQUENCY-DOMAIN MODELS
# =============================================================================

class SinglePassUNet3D(nn.Module):
    """One-pass 3D neural operator baseline (12 static + 2 q_col + 8 step-0 MPM residual = 22 ch)."""

    def __init__(self, base: int = 12):
        super().__init__()
        self.unet = BackboneUNet3D(22, 8, base=base)

    def forward(
        self,
        mpm: BatchedMPMBiot3D,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
        steps: int = 1,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        q0 = batch["q_col"]
        u0 = torch.zeros_like(q0)
        v0 = torch.zeros_like(q0)
        w0 = torch.zeros_like(q0)
        ru0, rv0, rw0, rq0 = mpm.preconditioned_residual(u0, v0, w0, q0, batch, pre)
        r0_8 = pack_complex_4(ru0, rv0, rw0, rq0)
        q0_2 = torch.stack([q0.real, q0.imag], dim=1)
        inp = torch.cat([pre["static_feats"], q0_2, r0_8], dim=1)
        du, dv, dw, dq = unpack_complex_4(self.unet(inp), batch["disp_free"], batch["flu_free"])
        return [(u0 + du, v0 + dv, w0 + dw, q0 + dq)]


class NaiveLoopedUNet3D(nn.Module):
    """Weight-tied 3D state-feedback loop WITHOUT MPM P2G physics residual (12 static + 8 state = 20 ch)."""

    def __init__(self, base: int = 12):
        super().__init__()
        self.unet = BackboneUNet3D(20, 8, base=base)
        nn.init.zeros_(self.unet.head.weight)
        nn.init.zeros_(self.unet.head.bias)

    def forward(
        self,
        mpm: BatchedMPMBiot3D,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
        steps: int = 4,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        q = batch["q_col"]
        u = torch.zeros_like(q)
        v = torch.zeros_like(q)
        w = torch.zeros_like(q)
        traj = []
        for _ in range(steps):
            s8 = pack_complex_4(u, v, w, q)
            inp = torch.cat([pre["static_feats"], s8], dim=1)
            du, dv, dw, dq = unpack_complex_4(self.unet(inp), batch["disp_free"], batch["flu_free"])
            u, v, w, q = u + du, v + dv, w + dw, q + dq
            traj.append((u, v, w, q))
        return traj


class LoopedMPMOperator3D(nn.Module):
    """3D Frequency-Domain Residual-Driven Looped MPM Neural Operator."""

    def __init__(self, base: int = 10):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 3
        self.m1 = ConvBlock3D(12, c1)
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
        mpm: BatchedMPMBiot3D,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
        steps: int = 4,
        detach_before: int = 0,
        use_minres_step: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        gates = self.encode_material(pre["static_feats"])
        q = batch["q_col"]
        u = torch.zeros_like(q)
        v = torch.zeros_like(q)
        w = torch.zeros_like(q)
        traj = []

        for k in range(steps):
            if detach_before > 0 and k == detach_before:
                u, v, w, q = u.detach(), v.detach(), w.detach(), q.detach()

            ru, rv, rw, rq = mpm.preconditioned_residual(u, v, w, q, batch, pre)
            r8 = pack_complex_4(ru, rv, rw, rq)
            rms = r8.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            step8 = rms * self.apply_vcycle(r8 / rms.clamp_min(1e-20), gates)
            du, dv, dw, dq = unpack_complex_4(step8, batch["disp_free"], batch["flu_free"])

            if use_minres_step:
                azu, azv, azw, azq = mpm.apply_operator(du, dv, dw, dq, batch)
                z0 = torch.zeros_like(azu)
                zu = torch.where(batch["disp_free"], azu / pre["du"], z0)
                zv = torch.where(batch["disp_free"], azv / pre["dv"], z0)
                zw = torch.where(batch["disp_free"], azw / pre["dw"], z0)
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
# 3D TIME-DOMAIN MODELS
# =============================================================================

class AutoregressiveMPMUNet3D(nn.Module):
    """3D black-box explicit state rollout baseline (12 static + 4 state + 2 BC = 18 ch)."""

    def __init__(self, base: int = 12):
        super().__init__()
        self.unet = BackboneUNet3D(18, 4, base=base)

    def step_predict(
        self,
        tmpm: BatchedTimeMPMBiot3D,
        u_n: torch.Tensor,
        v_n: torch.Tensor,
        w_n: torch.Tensor,
        q_n: torch.Tensor,
        fw_next: torch.Tensor,
        qdir_next: torch.Tensor,
        static_pre: Dict[str, torch.Tensor],
        case_batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u0, v0, w0, q0 = make_warm_start_3d(u_n, v_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)
        s4 = pack_real_4(u0, v0, w0, q0)
        bc2 = torch.stack([qdir_next, fw_next * 10.0], dim=1)
        inp = torch.cat([static_pre["step_feats"], s4, bc2], dim=1)
        du, dv, dw, dq = unpack_real_4(self.unet(inp), case_batch["disp_free"], case_batch["flu_free"])
        return u0 + du, v0 + dv, w0 + dw, q0 + dq


class SinglePassImplicitUNet3D(nn.Module):
    """1-pass 3D implicit step predictor using Step-0 MPM Backward-Euler residual (12 + 4 + 4 = 20 ch)."""

    def __init__(self, base: int = 12):
        super().__init__()
        self.unet = BackboneUNet3D(20, 4, base=base)

    def solve_step(
        self,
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
        pre: Dict[str, torch.Tensor] | None = None,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if pre is None:
            pre = tmpm.precompute_step(case_batch, g_mp_n)
        u0, v0, w0, q0 = make_warm_start_3d(u_n, v_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)
        ru0, rv0, rw0, rq0 = tmpm.preconditioned_residual(u0, v0, w0, q0, fw_next, bq_n, g_mp_n, case_batch, pre)
        inp = torch.cat([pre["step_feats"], pack_real_4(u0, v0, w0, q0), pack_real_4(ru0, rv0, rw0, rq0)], dim=1)
        du, dv, dw, dq = unpack_real_4(self.unet(inp), case_batch["disp_free"], case_batch["flu_free"])
        return [(u0 + du, v0 + dv, w0 + dw, q0 + dq)]


class DualLoopMPMOperator3D(nn.Module):
    """3D Dual-Loop Time-Domain Implicit Two-Phase MPM Neural Operator."""

    def __init__(self, base: int = 10):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 3
        self.m1 = ConvBlock3D(12, c1)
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
        pre: Dict[str, torch.Tensor] | None = None,
        steps: int = 4,
        detach_before: int = 0,
        use_minres_step: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if pre is None:
            pre = tmpm.precompute_step(case_batch, g_mp_n)
        gates = self.encode_step_context(pre["step_feats"])
        u, v, w, q = make_warm_start_3d(u_n, v_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)
        traj = []

        for k in range(steps):
            if detach_before > 0 and k == detach_before:
                u, v, w, q = u.detach(), v.detach(), w.detach(), q.detach()

            ru, rv, rw, rq = tmpm.preconditioned_residual(u, v, w, q, fw_next, bq_n, g_mp_n, case_batch, pre)
            r4 = pack_real_4(ru, rv, rw, rq)
            rms = r4.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            step4 = rms * self.apply_vcycle(r4 / rms.clamp_min(1e-20), gates)
            du, dv, dw, dq = unpack_real_4(step4, case_batch["disp_free"], case_batch["flu_free"])

            if use_minres_step:
                azu, azv, azw, azq = tmpm.apply_operator(du, dv, dw, dq, g_mp_n, case_batch)
                z0 = torch.zeros_like(azu)
                zu = torch.where(case_batch["disp_free"], azu / pre["du"], z0)
                zv = torch.where(case_batch["disp_free"], azv / pre["dv"], z0)
                zw = torch.where(case_batch["disp_free"], azw / pre["dw"], z0)
                zq = torch.where(case_batch["flu_free"], azq / pre["dp"], z0)
                z4 = pack_real_4(zu, zv, zw, zq)
                num = (z4 * r4).sum(dim=(1, 2, 3, 4))
                den = z4.square().sum(dim=(1, 2, 3, 4)).clamp_min(1e-24)
                alpha = (num / den).view(-1, 1, 1, 1)
                du, dv, dw, dq = alpha * du, alpha * dv, alpha * dw, alpha * dq

            u, v, w, q = u + du, v + dv, w + dw, q + dq
            traj.append((u, v, w, q))

        return traj
