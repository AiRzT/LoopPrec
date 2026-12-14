"""Time-Domain Dual-Loop Neural Architectures for Implicit Two-Phase u-p MPM:
  1. AutoregressiveMPMUNet: Black-box explicit state rollout X^{n+1} = X^n + NN(X^n, BC^{n+1}, Mat)
     (NeuralMPM-style baseline without Backward-Euler MPM residual or particle constitutive loop).
  2. SinglePassImplicitUNet: Outer MPM particle history/liquefaction loop + 1-pass implicit predictor.
  3. DualLoopMPMOperator: Outer MPM particle history/liquefaction loop + Inner weight-tied zero-bias
     residual-driven V-cycle (with softening-modulated gates and optional 1D MPM MinRes projection).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_mpm.models import BackboneUNet2D, ConvBlock, ModulatedZeroBiasBlock, DISP_SCALE
from looped_mpm.mpm_time_physics import BatchedTimeMPMBiot2D


def pack_real_3(u: torch.Tensor, w: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Pack real-valued (u, w, q) [B, H, W] -> [B, 3, H, W] with DISP_SCALE on displacements."""
    return torch.stack([u * DISP_SCALE, w * DISP_SCALE, q], dim=1)


def unpack_real_3(
    x3: torch.Tensor,
    disp_free: torch.Tensor,
    flu_free: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 3-channel real update -> BC-masked (du, dw, dq) [B, H, W]."""
    du = torch.where(disp_free, x3[:, 0] / DISP_SCALE, torch.zeros_like(x3[:, 0]))
    dw = torch.where(disp_free, x3[:, 1] / DISP_SCALE, torch.zeros_like(x3[:, 1]))
    dq = torch.where(flu_free, x3[:, 2], torch.zeros_like(x3[:, 2]))
    return du, dw, dq


def make_warm_start(
    u_n: torch.Tensor,
    w_n: torch.Tensor,
    q_n: torch.Tensor,
    qdir_next: torch.Tensor,
    case_batch: Dict[str, torch.Tensor],
    is_top: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct warm-start nodal state X^(0) for step t^n -> t^{n+1} satisfying exact Dirichlet BCs."""
    u0 = torch.where(case_batch["disp_free"], u_n, torch.zeros_like(u_n))
    w0 = torch.where(case_batch["disp_free"], w_n, torch.zeros_like(w_n))
    q0 = torch.where(case_batch["flu_free"], q_n, torch.zeros_like(q_n))
    q0 = torch.where(is_top.unsqueeze(0), qdir_next, q0)
    return u0, w0, q0


class AutoregressiveMPMUNet(nn.Module):
    """Black-box explicit state rollout baseline (no MPM Backward-Euler residual or particle constitutive loop)."""

    def __init__(self, base: int = 16):
        super().__init__()
        # 10 static step_feats (with initial g=1) + 3 prev state + 2 next wave BC (qdir, fw) = 15 channels
        self.unet = BackboneUNet2D(15, 3, base=base)

    def step_predict(
        self,
        tmpm: BatchedTimeMPMBiot2D,
        u_n: torch.Tensor,
        w_n: torch.Tensor,
        q_n: torch.Tensor,
        fw_next: torch.Tensor,
        qdir_next: torch.Tensor,
        static_pre: Dict[str, torch.Tensor],
        case_batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u0, w0, q0 = make_warm_start(u_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)
        s3 = pack_real_3(u0, w0, q0)
        bc2 = torch.stack([qdir_next, fw_next * 10.0], dim=1)
        inp = torch.cat([static_pre["step_feats"], s3, bc2], dim=1)
        du, dw, dq = unpack_real_3(self.unet(inp), case_batch["disp_free"], case_batch["flu_free"])
        return u0 + du, w0 + dw, q0 + dq


class SinglePassImplicitUNet(nn.Module):
    """1-pass implicit step predictor using Step-0 MPM Backward-Euler residual (no inner loop)."""

    def __init__(self, base: int = 16):
        super().__init__()
        # 10 step_feats (including current softened g_mp!) + 3 warm state + 3 step-0 MPM residual = 16 channels
        self.unet = BackboneUNet2D(16, 3, base=base)

    def solve_step(
        self,
        tmpm: BatchedTimeMPMBiot2D,
        u_n: torch.Tensor,
        w_n: torch.Tensor,
        q_n: torch.Tensor,
        fw_next: torch.Tensor,
        bq_n: torch.Tensor,
        qdir_next: torch.Tensor,
        g_mp_n: torch.Tensor,
        case_batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor] | None = None,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if pre is None:
            pre = tmpm.precompute_step(case_batch, g_mp_n)
        u0, w0, q0 = make_warm_start(u_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)
        ru0, rw0, rq0 = tmpm.preconditioned_residual(u0, w0, q0, fw_next, bq_n, g_mp_n, case_batch, pre)
        inp = torch.cat([pre["step_feats"], pack_real_3(u0, w0, q0), pack_real_3(ru0, rw0, rq0)], dim=1)
        du, dw, dq = unpack_real_3(self.unet(inp), case_batch["disp_free"], case_batch["flu_free"])
        return [(u0 + du, w0 + dw, q0 + dq)]


class DualLoopMPMOperator(nn.Module):
    """Dual-Loop Time-Domain Implicit Two-Phase MPM Neural Operator.

    Outer Loop (time n = 0 .. N_t - 1):
      Exact Lagrangian particle history, G2P cyclic shear stress, residual pore-pressure buildup,
      and degraded shear modulus g_p^n projected to the grid via P2G.

    Inner Loop (iteration k = 1 .. K):
      Weight-tied zero-bias V-cycle modulated by current permeability & softened stiffness gates,
      acting linearly on the Backward-Euler MPM nodal residual r_tilde^(k), with optional 1D MPM
      Minimal-Residual projection guaranteeing unconditional monotonic residual reduction.
    """

    def __init__(self, base: int = 12):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4
        # Step Material + Softening Context Encoder (runs ONCE per outer time step)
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

        # Zero-bias Multigrid Residual V-cycle (real 3-channel residual -> 3-channel update)
        self.e1 = ModulatedZeroBiasBlock(3, c1)
        self.e2 = ModulatedZeroBiasBlock(c1, c2)
        self.e3 = ModulatedZeroBiasBlock(c2, c3)
        self.bot = ModulatedZeroBiasBlock(c3, c4)
        self.d3 = ModulatedZeroBiasBlock(c4 + c3, c3)
        self.d2 = ModulatedZeroBiasBlock(c3 + c2, c2)
        self.d1 = ModulatedZeroBiasBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 3, 1, bias=False)
        nn.init.zeros_(self.head.weight)
        self.jacobi_skip = nn.Parameter(torch.tensor(0.60))

    def encode_step_context(self, step_feats: torch.Tensor):
        f1 = self.m1(step_feats)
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

    def apply_vcycle(self, r3: torch.Tensor, gates) -> torch.Tensor:
        (ge1a, ge1b), (ge2a, ge2b), (ge3a, ge3b), (gba, gbb), (gd3a, gd3b), (gd2a, gd2b), (gd1a, gd1b) = gates
        z1 = self.e1(r3, ge1a, ge1b)
        z2 = self.e2(F.avg_pool2d(z1, 2), ge2a, ge2b)
        z3 = self.e3(F.avg_pool2d(z2, 2), ge3a, ge3b)
        zb = self.bot(F.avg_pool2d(z3, 2), gba, gbb)
        u3 = self.d3(torch.cat([F.interpolate(zb, size=z3.shape[-2:], mode="bilinear", align_corners=False), z3], dim=1), gd3a, gd3b)
        u2 = self.d2(torch.cat([F.interpolate(u3, size=z2.shape[-2:], mode="bilinear", align_corners=False), z2], dim=1), gd2a, gd2b)
        u1 = self.d1(torch.cat([F.interpolate(u2, size=z1.shape[-2:], mode="bilinear", align_corners=False), z1], dim=1), gd1a, gd1b)
        return self.jacobi_skip * r3 + self.head(u1)

    def solve_step(
        self,
        tmpm: BatchedTimeMPMBiot2D,
        u_n: torch.Tensor,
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
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if pre is None:
            pre = tmpm.precompute_step(case_batch, g_mp_n)
        gates = self.encode_step_context(pre["step_feats"])
        u, w, q = make_warm_start(u_n, w_n, q_n, qdir_next, case_batch, tmpm.is_top)
        traj = []

        for k in range(steps):
            if detach_before > 0 and k == detach_before:
                u, w, q = u.detach(), w.detach(), q.detach()

            ru, rw, rq = tmpm.preconditioned_residual(u, w, q, fw_next, bq_n, g_mp_n, case_batch, pre)
            r3 = pack_real_3(ru, rw, rq)
            rms = r3.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
            step3 = rms * self.apply_vcycle(r3 / rms.clamp_min(1e-20), gates)
            du, dw, dq = unpack_real_3(step3, case_batch["disp_free"], case_batch["flu_free"])

            if use_minres_step:
                azu, azw, azq = tmpm.apply_operator(du, dw, dq, g_mp_n, case_batch)
                zu = torch.where(case_batch["disp_free"], azu / pre["du"], torch.zeros_like(azu))
                zw = torch.where(case_batch["disp_free"], azw / pre["dw"], torch.zeros_like(azw))
                zq = torch.where(case_batch["flu_free"], azq / pre["dp"], torch.zeros_like(azq))
                z3 = pack_real_3(zu, zw, zq)
                num = (z3 * r3).sum(dim=(1, 2, 3))
                den = z3.square().sum(dim=(1, 2, 3)).clamp_min(1e-24)
                alpha = (num / den).view(-1, 1, 1)
                du, dw, dq = alpha * du, alpha * dw, alpha * dq

            u, w, q = u + du, w + dw, q + dq
            traj.append((u, w, q))

        return traj

    @torch.no_grad()
    def rollout_trajectory(
        self,
        tmpm: BatchedTimeMPMBiot2D,
        case_batch: Dict[str, torch.Tensor],
        fw_seq: torch.Tensor,
        qdir_seq: torch.Tensor,
        inner_steps: int = 4,
        use_minres_step: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Full Dual-Loop Multi-Cycle Rollout (Outer particle liquefaction loop + Inner residual loop).

        Args:
          fw_seq:   [B, N_t, H, W]
          qdir_seq: [B, N_t, H, W]
        """
        B, n_t, H, W = fw_seq.shape
        device = fw_seq.device
        P = case_batch["vol_mp"].shape[1]

        u = torch.zeros((B, H, W), device=device)
        w = torch.zeros((B, H, W), device=device)
        q = torch.zeros((B, H, W), device=device)
        ru_mp = torch.zeros((B, P), device=device)
        g_mp = torch.ones((B, P), device=device)
        dq_g_mp = torch.zeros((B, P), device=device)

        u_out = [u]
        w_out = [w]
        q_out = [q]
        g_out = [g_mp]
        res_ratios = []

        for t_idx in range(n_t):
            bq_n = tmpm.assemble_step_rhs_from_particles(u, w, q, g_mp, dq_g_mp, case_batch)
            fw_next = fw_seq[:, t_idx]
            qdir_next = qdir_seq[:, t_idx]
            pre = tmpm.precompute_step(case_batch, g_mp)

            u0, w0, q0 = make_warm_start(u, w, q, qdir_next, case_batch, tmpm.is_top)
            r0 = pack_real_3(*tmpm.preconditioned_residual(u0, w0, q0, fw_next, bq_n, g_mp, case_batch, pre))
            r0_norm = r0.flatten(1).norm(dim=1).clamp_min(1e-20)

            inner_traj = self.solve_step(
                tmpm, u, w, q, fw_next, bq_n, qdir_next, g_mp, case_batch,
                pre=pre, steps=inner_steps, use_minres_step=use_minres_step,
            )
            u, w, q = inner_traj[-1]

            rk = pack_real_3(*tmpm.preconditioned_residual(u, w, q, fw_next, bq_n, g_mp, case_batch, pre))
            res_ratios.append((rk.flatten(1).norm(dim=1) / r0_norm).mean())

            ru_mp, g_mp, dq_g_mp = tmpm.advance_liquefaction_particles(u, w, ru_mp, g_mp, case_batch["vol_mp"])
            u_out.append(u)
            w_out.append(w)
            q_out.append(q)
            g_out.append(g_mp)

        return {
            "u_hist": torch.stack(u_out, dim=1),
            "w_hist": torch.stack(w_out, dim=1),
            "q_hist": torch.stack(q_out, dim=1),
            "g_hist": torch.stack(g_out, dim=1),
            "step_res_ratios": torch.stack(res_ratios),
        }
