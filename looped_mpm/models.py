"""Neural operator architectures on the MPM structured background grid:
  1. SinglePassUNet: Standard 1-pass U-Net (tested at 1x and 4x parameter budgets).
  2. NaiveLoopedUNet: Weight-tied state-feedback loop WITHOUT MPM P2G physics residual.
  3. LoopedMPMOperator: Material-modulated zero-bias Multigrid U-Net driven by exact MPM P2G residuals.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_mpm.mpm_physics import BatchedMPMBiot2D


DISP_SCALE = 20.0  # Balances dimensionless |u_tilde| (~0.05 m) with |q| (~1.0)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def pack_complex_3(u: torch.Tensor, w: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Pack complex (u, w, q) [B, H, W] -> real 6-channel tensor [B, 6, H, W] with DISP_SCALE on (u, w)."""
    return torch.stack([
        u.real * DISP_SCALE, u.imag * DISP_SCALE,
        w.real * DISP_SCALE, w.imag * DISP_SCALE,
        q.real, q.imag,
    ], dim=1)


def unpack_complex_3(
    x6: torch.Tensor,
    disp_free: torch.Tensor,
    flu_free: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 6-channel real update -> masked complex (du, dw, dq) [B, H, W]."""
    du = torch.complex(x6[:, 0], x6[:, 1]) / DISP_SCALE
    dw = torch.complex(x6[:, 2], x6[:, 3]) / DISP_SCALE
    dq = torch.complex(x6[:, 4], x6[:, 5])
    du = torch.where(disp_free, du, torch.zeros_like(du))
    dw = torch.where(disp_free, dw, torch.zeros_like(dw))
    dq = torch.where(flu_free, dq, torch.zeros_like(dq))
    return du, dw, dq


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        groups = min(8, c_out)
        while c_out % groups != 0:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(groups, c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(groups, c_out),
            nn.SiLU(inplace=True),
        )
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class BackboneUNet2D(nn.Module):
    """4-level 2D U-Net on (32, 64) MPM background grid."""

    def __init__(self, c_in: int, c_out: int, base: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4
        self.enc1 = ConvBlock(c_in, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.bot = ConvBlock(c3, c4)
        self.dec3 = ConvBlock(c4 + c3, c3)
        self.dec2 = ConvBlock(c3 + c2, c2)
        self.dec1 = ConvBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bot(F.avg_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return self.head(d1)


class SinglePassUNet(nn.Module):
    """One-pass neural operator baseline (given column start + Step-0 MPM residual + material grid)."""

    def __init__(self, base: int = 24):
        super().__init__()
        # 10 static + 2 q_col + 6 step-0 MPM residual = 18 input channels
        self.unet = BackboneUNet2D(18, 6, base=base)

    def forward(
        self,
        mpm: BatchedMPMBiot2D,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
        steps: int = 1,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        q0 = batch["q_col"]
        u0 = torch.zeros_like(q0)
        w0 = torch.zeros_like(q0)
        ru0, rw0, rq0 = mpm.preconditioned_residual(u0, w0, q0, batch, pre)
        r0_6 = pack_complex_3(ru0, rw0, rq0)
        q0_2 = torch.stack([q0.real, q0.imag], dim=1)
        inp = torch.cat([pre["static_feats"], q0_2, r0_6], dim=1)
        du, dw, dq = unpack_complex_3(self.unet(inp), batch["disp_free"], batch["flu_free"])
        return [(u0 + du, w0 + dw, q0 + dq)]


class NaiveLoopedUNet(nn.Module):
    """Weight-tied state-feedback loop WITHOUT MPM P2G physical residual feedback."""

    def __init__(self, base: int = 22):
        super().__init__()
        # 10 static + 6 current state = 16 input channels
        self.unet = BackboneUNet2D(16, 6, base=base)
        nn.init.zeros_(self.unet.head.weight)
        nn.init.zeros_(self.unet.head.bias)

    def forward(
        self,
        mpm: BatchedMPMBiot2D,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
        steps: int = 4,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        q = batch["q_col"]
        u = torch.zeros_like(q)
        w = torch.zeros_like(q)
        traj = []
        for _ in range(steps):
            s6 = pack_complex_3(u, w, q)
            inp = torch.cat([pre["static_feats"], s6], dim=1)
            du, dw, dq = unpack_complex_3(self.unet(inp), batch["disp_free"], batch["flu_free"])
            u, w, q = u + du, w + dw, q + dq
            traj.append((u, w, q))
        return traj


class ModulatedZeroBiasBlock(nn.Module):
    """Strictly linear in residual x (zero bias, no nonlinear activation on x),
    richly nonlinear in material modulation gates (g1, g2).
    Guarantees F(0; Mat) == 0 and F(c * r; Mat) == c * F(r; Mat) identically!
    """

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.skip = nn.Conv2d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x) * (1.0 + torch.tanh(g1))
        h = self.conv2(h) * (1.0 + torch.tanh(g2))
        return 0.5 * h + self.skip(x)


class LoopedMPMOperator(nn.Module):
    """Residual-Driven Looped MPM Neural Solver (Learned Multigrid Preconditioner on MPM Grid).

    - Material Hyper-Encoder runs ONCE on static MPM particle-projected features.
    - Inside loop k = 1..K:
        1. Exact MPM G2P -> Particle Stress/Darcy -> P2G computes Jacobi-scaled residual r_tilde^(k).
        2. Weight-tied zero-bias modulated V-cycle maps r_tilde^(k) -> nodal update delta_X^(k).
        3. Exact fixed point: r_tilde == 0 => delta_X == 0, scale-equivariant across all magnitudes.
        4. Optional 1D MPM minimal-residual step guarantees monotonic residual decrease at any K.
    """

    def __init__(self, base: int = 18):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4
        # Material Context Encoder (runs once per case)
        self.m1 = ConvBlock(10, c1)
        self.m2 = ConvBlock(c1, c2)
        self.m3 = ConvBlock(c2, c3)
        self.m4 = ConvBlock(c3, c4)

        self.g_e1 = nn.Conv2d(c1, 2 * c1, 1)
        self.g_e2 = nn.Conv2d(c2, 2 * c2, 1)
        self.g_e3 = nn.Conv2d(c3, 2 * c3, 1)
        self.g_b = nn.Conv2d(c4, 2 * c4, 1)
        self.g_d3 = nn.Conv2d(c3, 2 * c3, 1)
        self.g_d2 = nn.Conv2d(c2, 2 * c2, 1)
        self.g_d1 = nn.Conv2d(c1, 2 * c1, 1)

        # Zero-bias Multigrid Residual V-cycle (weight-tied across all loop steps K)
        self.e1 = ModulatedZeroBiasBlock(6, c1)
        self.e2 = ModulatedZeroBiasBlock(c1, c2)
        self.e3 = ModulatedZeroBiasBlock(c2, c3)
        self.bot = ModulatedZeroBiasBlock(c3, c4)
        self.d3 = ModulatedZeroBiasBlock(c4 + c3, c3)
        self.d2 = ModulatedZeroBiasBlock(c3 + c2, c2)
        self.d1 = ModulatedZeroBiasBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 6, 1, bias=False)
        nn.init.zeros_(self.head.weight)
        # Learnable damped Jacobi skip weight (starts at 0.55)
        self.jacobi_skip = nn.Parameter(torch.tensor(0.55))

    def encode_material(self, static_feats: torch.Tensor) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        f1 = self.m1(static_feats)
        f2 = self.m2(F.avg_pool2d(f1, 2))
        f3 = self.m3(F.avg_pool2d(f2, 2))
        f4 = self.m4(F.avg_pool2d(f3, 2))
        return (
            self.g_e1(f1).chunk(2, dim=1),
            self.g_e2(f2).chunk(2, dim=1),
            self.g_e3(f3).chunk(2, dim=1),
            self.g_b(f4).chunk(2, dim=1),
            self.g_d3(f3).chunk(2, dim=1),
            self.g_d2(f2).chunk(2, dim=1),
            self.g_d1(f1).chunk(2, dim=1),
        )

    def apply_vcycle(
        self,
        r6: torch.Tensor,
        gates: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
    ) -> torch.Tensor:
        (ge1a, ge1b), (ge2a, ge2b), (ge3a, ge3b), (gba, gbb), (gd3a, gd3b), (gd2a, gd2b), (gd1a, gd1b) = gates
        z1 = self.e1(r6, ge1a, ge1b)
        z2 = self.e2(F.avg_pool2d(z1, 2), ge2a, ge2b)
        z3 = self.e3(F.avg_pool2d(z2, 2), ge3a, ge3b)
        zb = self.bot(F.avg_pool2d(z3, 2), gba, gbb)
        u3 = self.d3(torch.cat([F.interpolate(zb, size=z3.shape[-2:], mode="bilinear", align_corners=False), z3], dim=1), gd3a, gd3b)
        u2 = self.d2(torch.cat([F.interpolate(u3, size=z2.shape[-2:], mode="bilinear", align_corners=False), z2], dim=1), gd2a, gd2b)
        u1 = self.d1(torch.cat([F.interpolate(u2, size=z1.shape[-2:], mode="bilinear", align_corners=False), z1], dim=1), gd1a, gd1b)
        return self.jacobi_skip * r6 + self.head(u1)

    def forward(
        self,
        mpm: BatchedMPMBiot2D,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
        steps: int = 4,
        detach_before: int = 0,
        use_minres_step: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        gates = self.encode_material(pre["static_feats"])
        q = batch["q_col"]
        u = torch.zeros_like(q)
        w = torch.zeros_like(q)
        traj = []

        for k in range(steps):
            if detach_before > 0 and k == detach_before:
                u, w, q = u.detach(), w.detach(), q.detach()

            ru, rw, rq = mpm.preconditioned_residual(u, w, q, batch, pre)
            r6 = pack_complex_3(ru, rw, rq)

            # Per-case RMS normalization during forward keeps conv activations O(1) across 10^-6..10^0
            rms = r6.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
            safe_rms = rms.clamp_min(1e-20)
            step6 = rms * self.apply_vcycle(r6 / safe_rms, gates)
            du, dw, dq = unpack_complex_3(step6, batch["disp_free"], batch["flu_free"])

            if use_minres_step:
                # 1D MPM minimal-residual step size alpha_k = <r_tilde, A_tilde(d)> / ||A_tilde(d)||^2
                azu, azw, azq = mpm.apply_operator(du, dw, dq, batch)
                zu = torch.where(batch["disp_free"], azu / pre["du"], torch.zeros_like(azu))
                zw = torch.where(batch["disp_free"], azw / pre["dw"], torch.zeros_like(azw))
                zq = torch.where(batch["flu_free"], azq / pre["dp"], torch.zeros_like(azq))
                z6 = pack_complex_3(zu, zw, zq)
                # Complex inner product on packed real/imag pairs
                r_c = torch.complex(r6[:, 0::2], r6[:, 1::2])
                z_c = torch.complex(z6[:, 0::2], z6[:, 1::2])
                num = (z_c.conj() * r_c).sum(dim=(1, 2, 3))
                den = (z_c.conj() * z_c).real.sum(dim=(1, 2, 3)).clamp_min(1e-24)
                alpha = (num / den).view(-1, 1, 1)
                du, dw, dq = alpha * du, alpha * dw, alpha * dq

            u, w, q = u + du, w + dw, q + dq
            traj.append((u, w, q))

        return traj
