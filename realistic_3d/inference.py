"""Run the frozen Precision v2 3D Biot frequency and time operators on physical inputs.

Each solve handles one buried-pipe case. Nodal arrays use (z, y, x) ordering.
Multiply q by p0_pa for pressure in Pa and u, v, w by p0_pa/G0_pa
for displacement in metres. The frequency fields are complex amplitudes. Time
fields include the zero initial state at index 0. Coordinates are in metres.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch

from .realistic_models_3d import (
    RealisticDualLoopMPM3D, RealisticLoopedMPM3D,
    batched_krylov_freq_3d, batched_krylov_time_3d,
)
from .realistic_mpm_3d import (
    RealisticFlume3DConfig, RealisticTimeFlume3DConfig, StretchedMPMGeometry3D,
    build_stretched_nodes_1d, generate_realistic_trench_case_3d,
)
from .realistic_time_mpm_3d import (
    BatchedRealisticMPM3D, BatchedRealisticTimeMPM3D, mudline_wave_time_realistic_3d,
)


@dataclass
class FrozenOperators:
    frequency_model: RealisticLoopedMPM3D
    time_model: RealisticDualLoopMPM3D
    frequency_config: RealisticFlume3DConfig
    time_config: RealisticTimeFlume3DConfig
    device: torch.device


def load_operators(device="cpu", checkpoint=None) -> FrozenOperators:
    """Load both frozen networks and original grid/material configurations.

    Use device="cuda" (or "cuda:0") for an available CUDA GPU. The default
    checkpoint is weights/precision_v2.pt next to this module.
    """
    if checkpoint is None:
        checkpoint = Path(__file__).with_name("weights") / "precision_v2.pt"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = torch.device(device)
    frequency = RealisticLoopedMPM3D(base=16)
    time = RealisticDualLoopMPM3D(base=16)
    frequency.load_state_dict(weights["looped_f"], strict=True)
    time.load_state_dict(weights["dl_t"], strict=True)
    return FrozenOperators(frequency.to(device).eval().requires_grad_(False),
                           time.to(device).eval().requires_grad_(False),
                           RealisticFlume3DConfig(**weights["fcfg"]),
                           RealisticTimeFlume3DConfig(**weights["tcfg"]), device)


def load_case(name: str) -> dict:
    """Load the physical input for 'sun', 'id', 'ood' or 'time'.

    The returned dict contains wave and pipe parameters and log10k_grid, a
    tuple (xs, ys, zs, values) on the original conductivity sampling grid.
    values[z,y,x] is log10 of hydraulic conductivity expressed in m/s.
    """
    if name not in ("sun", "id", "ood", "time"):
        raise ValueError("Choose a benchmark input from 'sun', 'id', 'ood', 'time'.")
    with np.load(Path(__file__).with_name("benchmark_inputs.npz"), allow_pickle=False) as src:
        case = json.loads(str(src[f"{name}_metadata"].item()))
        case["log10k_grid"] = tuple(src[f"{name}_{key}"] for key in
                                    ("xs", "ys", "zs", "conductivity_log10"))
    return case


def make_trench_case(config, seed: int, *, hard_ood: bool = False) -> dict:
    """Generate a heterogeneous buried-pipe case directly on config's cells."""
    axes = build_stretched_nodes_1d(config)
    centres = [0.5 * (a[:-1] + a[1:]) for a in axes]
    return generate_realistic_trench_case_3d(np.random.default_rng(seed), config,
                                             *centres, hard_ood=hard_ood, allow_uniform=False)


def _one(value, dtype, device):
    """Add the solver's leading single-case batch dimension."""
    return torch.as_tensor(value, dtype=dtype, device=device).unsqueeze(0)


def _physical_batch(geom, case, device):
    info = geom.case_masks_and_params(case)
    shape = (geom.nz_n, geom.ny_n, geom.nx_n)
    batch = {key: _one(info[key].reshape(shape), torch.bool, device) for key in
             ("u_free", "v_free", "w_free", "flu_free", "active_node")}
    batch["nodal_vol"] = _one(info["nodal_vol"].reshape(shape), torch.float32, device)
    for key in ("vol_mp", "kr_mp", "pen_N", "pen_w"):
        batch[key] = _one(info[key], torch.float32, device)
    batch["pen_conn"] = _one(info["pen_conn"], torch.long, device)
    return info, batch


def _result_grid(geom, info, case):
    return dict(x_nodes=geom.x_nodes_1d, y_nodes=geom.y_nodes_1d, z_nodes=geom.z_nodes_1d,
                active_node=info["active_node"].reshape(geom.nz_n, geom.ny_n, geom.nx_n),
                p0_pa=float(case["p0_pa"]), G0_pa=float(geom.cfg.shear_modulus))


def _check_count(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@torch.inference_mode()
def solve_frequency(operators: FrozenOperators, case=None, *, config=None, krylov_steps=20) -> dict:
    """Compute complex64 u, v, w, q on the stretched nodal grid (default Sun Test 10).

    For a custom buried-pipe case supply xc, zc (m), period (s), p0_pa (Pa),
    kx, ky and kw (angular wavenumbers in rad/m), and a conductivity field.
    Use log10k[z,y,x] on the solver's cell centres, or supply log10k_grid as
    in load_case() on an independent, increasing rectilinear grid. When both
    appear, the independent grid takes precedence. config can override the
    checkpoint's RealisticFlume3DConfig.
    """
    _check_count("krylov_steps", krylov_steps)
    if case is None:
        case = load_case("sun")
    geom = StretchedMPMGeometry3D(config or operators.frequency_config)
    device = operators.device
    info, batch = _physical_batch(geom, case, device)
    shape = (geom.nz_n, geom.ny_n, geom.nx_n)
    for key in ("q_col", "fw_top"):
        batch[key] = _one(info[key].reshape(shape), torch.complex64, device)
    for key in ("mp_num", "me_num"):
        batch[key] = _one(info[key], torch.float32, device)
    for key in ("kx", "ky"):
        batch[key] = _one(case[key], torch.float32, device)
    mpm = BatchedRealisticMPM3D(geom, device)
    pre = mpm.precompute_batch(batch)
    fields = batched_krylov_freq_3d(mpm, batch, pre, operators.frequency_model, steps=krylov_steps)
    result = _result_grid(geom, info, case)
    result.update({name: field[0].cpu().numpy() for name, field in zip("uvwq", fields)})
    return result


@torch.inference_mode()
def solve_time(operators: FrozenOperators, case=None, *, config=None, n_steps=48, krylov_steps=16) -> dict:
    """Roll out the ordinary Precision v2 time operator from rest (default Sumer input).

    case follows solve_frequency(). config can override the checkpoint's
    RealisticTimeFlume3DConfig. Boundary pressure and traction are generated
    at each time. Particle pressure, strain and cyclic softening are advanced
    from the predicted fields, using backward Euler at the first step and
    BDF2 thereafter. u, v, w, q are float32 arrays of shape (n_steps+1,z,y,x).
    time_s is in seconds. ru_final contains the cyclic-softening model's
    internal r_u at each material point. g_final gives G/G0 in the same order.
    """
    _check_count("n_steps", n_steps)
    _check_count("krylov_steps", krylov_steps)
    if case is None:
        case = load_case("time")
    config = config or operators.time_config
    device = operators.device
    geom = StretchedMPMGeometry3D(config)
    info, batch = _physical_batch(geom, case, device)
    period = float(case["period"])
    dt = period / config.steps_per_wave
    k_ref = 10.0 ** float(info["mean_log10k"])
    batch["cp_num"] = _one(config.gamma_w * config.storage / (dt * k_ref), torch.float32, device)
    batch["ce_num"] = _one(config.gamma_w / (dt * k_ref * config.shear_modulus), torch.float32, device)
    batch["p0_pa"] = _one(case["p0_pa"], torch.float32, device)
    batch["period"] = _one(period, torch.float32, device)
    mpm = BatchedRealisticTimeMPM3D(geom, config, device)
    shape = (geom.nz_n, geom.ny_n, geom.nx_n)
    fields = tuple(torch.zeros((1, *shape), dtype=torch.float32, device=device) for _ in "uvwq")
    history = {key: [field] for key, field in zip("uvwq", fields)}
    particles = torch.zeros_like(batch["vol_mp"])
    qp, ev, qp_prev, ev_prev = particles, particles, particles, particles
    ru, rate, rate_prev = particles, particles, particles
    g = torch.ones_like(particles)
    time_s = dt * np.arange(n_steps + 1, dtype=np.float64)
    for step in range(n_steps):
        fw, qdir = mudline_wave_time_realistic_3d(
            geom, float(case["kx"]), float(case["ky"]), 2.0 * math.pi / period, period,
            time_s[step + 1])
        fw = _one(fw.reshape(shape), torch.float32, device)
        qdir = _one(qdir.reshape(shape), torch.float32, device)
        a_bdf = 1.0 if step == 0 else 1.5
        bq = mpm.assemble_bdf2_rhs_from_particles(qp, ev, qp_prev, ev_prev, rate, rate_prev,
                                                  step, batch)
        pre = mpm.precompute_step(batch, g, a_bdf=a_bdf)
        fields = batched_krylov_time_3d(mpm, *fields, fw, bq, qdir, g, batch, operators.time_model,
                                        pre=pre, steps=krylov_steps, a_bdf=a_bdf)
        qp_prev, ev_prev = qp, ev
        qp, ev, ru, g, next_rate = mpm.advance_liquefaction_trapezoidal(*fields, ru, g, rate, batch)
        rate_prev, rate = rate, next_rate
        for key, field in zip("uvwq", fields):
            history[key].append(field)
    result = _result_grid(geom, info, case)
    result.update({key: torch.cat(frames, dim=0).cpu().numpy() for key, frames in history.items()})
    result.update(time_s=time_s, ru_final=ru[0].cpu().numpy(), g_final=g[0].cpu().numpy())
    return result
