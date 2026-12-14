"""Automated mathematical & physical verification suite for Looped-MPM-Biot."""
from __future__ import annotations

import numpy as np
import torch

from looped_mpm import (
    BatchedMPMBiot2D,
    BatchedMPMBiot3D,
    BatchedTimeMPMBiot2D,
    BatchedTimeMPMBiot3D,
    BiotMPM3DConfig,
    BiotMPMConfig,
    DualLoopMPMOperator,
    DualLoopMPMOperator3D,
    LoopedMPMOperator,
    LoopedMPMOperator3D,
    MPMGridGeometry,
    MPMGridGeometry3D,
    TimeBiotMPM3DConfig,
    TimeBiotMPMConfig,
    adaptive_looped_time_step,
    adaptive_looped_time_step_3d,
    generate_seabed_case,
    generate_seabed_case_3d,
    hsu_jeng_3d_analytical_seabed,
    make_time_geometry,
    make_time_geometry_3d,
    matrix_free_fgmres_time_step,
    matrix_free_fgmres_time_step_3d,
    simulate_time_trajectory_exact,
    simulate_time_trajectory_exact_3d,
    solve_case_exact_mpm,
    solve_case_exact_mpm_3d,
)
from looped_mpm.models import pack_complex_3
from looped_mpm.models_3d import make_warm_start_3d, pack_complex_4, pack_real_4
from looped_mpm.time_models import make_warm_start, pack_real_3


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_frequency_domain_mpm_consistency_and_fixed_point():
    dev = _device()
    cfg = BiotMPMConfig()
    geom = MPMGridGeometry(cfg)
    rng = np.random.default_rng(123)
    case = generate_seabed_case(rng, cfg, hard_ood=True)
    sol = solve_case_exact_mpm(geom, case)

    mpm = BatchedMPMBiot2D(geom, dev)
    batch = {
        "vol_mp": torch.tensor(sol["vol_mp"][None], device=dev),
        "kr_mp": torch.tensor(sol["kr_mp"][None], device=dev),
        "mp_num": torch.tensor([sol["mp_num"]], dtype=torch.float32, device=dev),
        "me_num": torch.tensor([sol["me_num"]], dtype=torch.float32, device=dev),
        "disp_free": torch.tensor(sol["disp_free"][None], device=dev),
        "flu_free": torch.tensor(sol["flu_free"][None], device=dev),
        "active_node": torch.tensor(sol["active_node"][None], device=dev),
        "nodal_vol": torch.tensor(sol["nodal_vol"][None], device=dev),
        "fw_top": torch.tensor(sol["fw_top"][None], device=dev),
        "kx": torch.tensor([case["kx"]], dtype=torch.float32, device=dev),
        "q_col": torch.tensor(sol["q_col"][None], device=dev),
    }
    pre = mpm.precompute_batch(batch)
    u = torch.tensor(sol["u"][None], device=dev)
    w = torch.tensor(sol["w"][None], device=dev)
    q = torch.tensor(sol["q"][None], device=dev)

    ru, rw, rq = mpm.preconditioned_residual(u, w, q, batch, pre)
    r0 = pack_complex_3(*mpm.preconditioned_residual(torch.zeros_like(u), torch.zeros_like(w), batch["q_col"], batch, pre))
    r_gt = pack_complex_3(ru, rw, rq)
    assert float(r_gt.norm() / r0.norm()) < 1e-3, "Exact frequency-domain MPM solution must yield near-zero P2G residual"

    # Strict zero-bias fixed point & linear scale equivariance of V-cycle
    net = LoopedMPMOperator(base=8).to(dev).eval()
    # Give non-zero head weights so V-cycle is non-trivial
    torch.nn.init.normal_(net.head.weight, std=0.05)
    with torch.no_grad():
        gates = net.encode_material(pre["static_feats"])
        z_zero = net.apply_vcycle(torch.zeros_like(r0), gates)
        assert float(z_zero.abs().max()) == 0.0, "Zero residual must produce identically zero update"

        x_rand = torch.randn_like(r0)
        scale = 37.5
        y_base = net.apply_vcycle(x_rand, gates)
        diff = (net.apply_vcycle(scale * x_rand, gates) - scale * y_base).abs().max()
        # Relative check: GPU Conv2d may run in TF32 (~1e-3 mantissa), so normalise by output magnitude.
        rel_diff = diff / (scale * y_base.abs().max()).clamp_min(1e-12)
    assert float(rel_diff) < 5e-4, f"Zero-bias modulated V-cycle must be scale-equivariant (rel diff {float(rel_diff):.2e})"


def test_time_domain_implicit_mpm_particle_loop_and_solvers():
    dev = _device()
    tcfg = TimeBiotMPMConfig()
    geom = make_time_geometry(tcfg)
    rng = np.random.default_rng(456)
    case = generate_seabed_case(rng, geom.cfg, hard_ood=True)
    traj = simulate_time_trajectory_exact(geom, tcfg, case, n_steps=10)

    tmpm = BatchedTimeMPMBiot2D(geom, tcfg, dev)
    cb = {
        "vol_mp": torch.tensor(traj["vol_mp"][None], device=dev),
        "kr_mp": torch.tensor(traj["kr_mp"][None], device=dev),
        "cp_num": torch.tensor([traj["cp_num"]], dtype=torch.float32, device=dev),
        "ce_num": torch.tensor([traj["ce_num"]], dtype=torch.float32, device=dev),
        "disp_free": torch.tensor(traj["disp_free"][None], device=dev),
        "flu_free": torch.tensor(traj["flu_free"][None], device=dev),
        "active_node": torch.tensor(traj["active_node"][None], device=dev),
        "nodal_vol": torch.tensor(traj["nodal_vol"][None], device=dev),
    }

    # Verify GPU particle-history RHS assembly & liquefaction update match NumPy trajectory
    ru_gpu = torch.zeros((1, geom.n_mp), device=dev)
    g_gpu = torch.ones((1, geom.n_mp), device=dev)
    dq_g_gpu = torch.zeros((1, geom.n_mp), device=dev)
    for s in range(5):
        u_n = torch.tensor(traj["u_hist"][s][None], device=dev)
        w_n = torch.tensor(traj["w_hist"][s][None], device=dev)
        q_n = torch.tensor(traj["q_hist"][s][None], device=dev)
        bq_gpu = tmpm.assemble_step_rhs_from_particles(u_n, w_n, q_n, g_gpu, dq_g_gpu, cb)
        bq_ref = torch.tensor(traj["bq_hist"][s][None], device=dev)
        rel_bq_err = float((bq_gpu - bq_ref).norm() / bq_ref.norm().clamp_min(1e-12))
        assert rel_bq_err < 1e-5, f"Step {s} GPU particle RHS mismatch: {rel_bq_err}"

        u_next = torch.tensor(traj["u_hist"][s + 1][None], device=dev)
        w_next = torch.tensor(traj["w_hist"][s + 1][None], device=dev)
        ru_gpu, g_gpu, dq_g_gpu = tmpm.advance_liquefaction_particles(u_next, w_next, ru_gpu, g_gpu, cb["vol_mp"])

    g_ref = torch.tensor(traj["g_hist"][5][None], device=dev)
    assert float((g_gpu - g_ref).abs().max()) < 1e-5, "GPU particle liquefaction softening must match exact trajectory"

    # Verify monotonic 1D MinRes decrease & FGMRES convergence on step 5 -> 6
    s = 5
    u_n = torch.tensor(traj["u_hist"][s][None], device=dev)
    w_n = torch.tensor(traj["w_hist"][s][None], device=dev)
    q_n = torch.tensor(traj["q_hist"][s][None], device=dev)
    fw_next = torch.tensor(traj["fw_hist"][s][None], device=dev)
    bq_n = torch.tensor(traj["bq_hist"][s][None], device=dev)
    qdir_next = torch.tensor(traj["qdir_hist"][s][None], device=dev)
    g_n = torch.tensor(traj["g_hist"][s][None], device=dev)

    dnet = DualLoopMPMOperator(base=8).to(dev).eval()
    pre = tmpm.precompute_step(cb, g_n)
    u0, w0, q0 = make_warm_start(u_n, w_n, q_n, qdir_next, cb, tmpm.is_top)
    r_prev = float(pack_real_3(*tmpm.preconditioned_residual(u0, w0, q0, fw_next, bq_n, g_n, cb, pre)).norm())

    inner_states = dnet.solve_step(
        tmpm, u_n, w_n, q_n, fw_next, bq_n, qdir_next, g_n, cb, pre=pre, steps=6, use_minres_step=True
    )
    for k_idx, (uk, wk, qk) in enumerate(inner_states):
        rk = float(pack_real_3(*tmpm.preconditioned_residual(uk, wk, qk, fw_next, bq_n, g_n, cb, pre)).detach().norm())
        assert rk <= r_prev * 1.0001, f"1D MinRes step {k_idx+1} must never increase residual ({rk} vs {r_prev})"
        r_prev = rk

    # Test adaptive-K & matrix-free FGMRES
    _, _, _, k_used = adaptive_looped_time_step(
        dnet, tmpm, u_n, w_n, q_n, fw_next, bq_n, qdir_next, g_n, cb, rel_tol=0.95, max_steps=8
    )
    assert int(k_used.item()) >= 1

    (_, _, _), fgmres_hist = matrix_free_fgmres_time_step(
        tmpm, u_n, w_n, q_n, fw_next, bq_n, qdir_next, g_n, cb, neural_precond=dnet, max_iter=10
    )
    assert fgmres_hist[-1] < fgmres_hist[0], "FGMRES must strictly decrease residual"


def test_hsu_jeng_3d_analytical_pde_and_bcs():
    """Verify exact 3D oblique-wave Hsu-Jeng analytical Biot solution via high-order finite differences."""
    cfg = BiotMPM3DConfig()
    k_perm = 1.0e-3
    period = 1.50
    beta_deg = 32.0
    lam = cfg.lam_star
    omega = 2.0 * np.pi / period
    mp = omega * cfg.gamma_w * cfg.storage / k_perm
    me = omega * cfg.gamma_w / (k_perm * cfg.shear_modulus)

    # Check interior PDEs at z = 0.25, x = 0.15, y = -0.10 via central differences
    eps = 1e-5
    x0, y0, z0 = 0.15, -0.10, 0.25

    def eval_pt(x, y, z):
        return hsu_jeng_3d_analytical_seabed(np.array([z]), np.array([x]), np.array([y]), cfg, k_perm, period, beta_deg)

    u0, v0, w0, q0 = [a[0] for a in eval_pt(x0, y0, z0)]

    def d1(fn_idx, axis):
        dx = eps if axis == 0 else 0.0
        dy = eps if axis == 1 else 0.0
        dz = eps if axis == 2 else 0.0
        p = eval_pt(x0 + dx, y0 + dy, z0 + dz)[fn_idx][0]
        m = eval_pt(x0 - dx, y0 - dy, z0 - dz)[fn_idx][0]
        return (p - m) / (2.0 * eps)

    def d2(fn_idx, ax1, ax2):
        if ax1 == ax2:
            d = [0.0, 0.0, 0.0]; d[ax1] = eps
            p = eval_pt(x0 + d[0], y0 + d[1], z0 + d[2])[fn_idx][0]
            m = eval_pt(x0 - d[0], y0 - d[1], z0 - d[2])[fn_idx][0]
            c = eval_pt(x0, y0, z0)[fn_idx][0]
            return (p - 2.0 * c + m) / (eps * eps)
        d1v = [0.0, 0.0, 0.0]; d1v[ax1] = eps
        d2v = [0.0, 0.0, 0.0]; d2v[ax2] = eps
        pp = eval_pt(x0 + d1v[0] + d2v[0], y0 + d1v[1] + d2v[1], z0 + d1v[2] + d2v[2])[fn_idx][0]
        pm = eval_pt(x0 + d1v[0] - d2v[0], y0 + d1v[1] - d2v[1], z0 + d1v[2] - d2v[2])[fn_idx][0]
        mp_v = eval_pt(x0 - d1v[0] + d2v[0], y0 - d1v[1] + d2v[1], z0 - d1v[2] + d2v[2])[fn_idx][0]
        mm = eval_pt(x0 - d1v[0] - d2v[0], y0 - d1v[1] - d2v[1], z0 - d1v[2] - d2v[2])[fn_idx][0]
        return (pp - pm - mp_v + mm) / (4.0 * eps * eps)

    # Fluid mass balance: -lap(q) + i*mp*q + i*me*div(u) = 0
    lap_q = d2(3, 0, 0) + d2(3, 1, 1) + d2(3, 2, 2)
    div_u = d1(0, 0) + d1(1, 1) + d1(2, 2)
    res_q = -lap_q + 1j * mp * q0 + 1j * me * div_u
    assert abs(res_q) < 1e-4, f"3D analytical fluid PDE residual too large: {abs(res_q)}"

    # Momentum balance: -(lam+1)*grad(div u) - lap(u) + grad(q) = 0
    dev_dx = d2(0, 0, 0) + d2(1, 1, 0) + d2(2, 2, 0)
    dev_dy = d2(0, 0, 1) + d2(1, 1, 1) + d2(2, 2, 1)
    dev_dz = d2(0, 0, 2) + d2(1, 1, 2) + d2(2, 2, 2)
    lap_u = d2(0, 0, 0) + d2(0, 1, 1) + d2(0, 2, 2)
    lap_v = d2(1, 0, 0) + d2(1, 1, 1) + d2(1, 2, 2)
    lap_w = d2(2, 0, 0) + d2(2, 1, 1) + d2(2, 2, 2)
    res_u = -(lam + 1.0) * dev_dx - lap_u + d1(3, 0)
    res_v = -(lam + 1.0) * dev_dy - lap_v + d1(3, 1)
    res_w = -(lam + 1.0) * dev_dz - lap_w + d1(3, 2)
    assert max(abs(res_u), abs(res_v), abs(res_w)) < 1e-4, f"3D analytical momentum residual: {res_u}, {res_v}, {res_w}"

    # Bottom BCs at z = 0: u = v = w = 0, dq/dz = 0
    ub, vb, wb, qb = [a[0] for a in eval_pt(x0, y0, 0.0)]
    qb_eps = eval_pt(x0, y0, eps)[3][0]
    assert max(abs(ub), abs(vb), abs(wb)) < 1e-12
    assert abs((qb_eps - qb) / eps) < 1e-4

    # Top BC at z = Hs: |q| == 1.0
    qt = eval_pt(x0, y0, cfg.hs)[3][0]
    assert abs(abs(qt) - 1.0) < 1e-12


def test_3d_frequency_and_time_domain_mpm_consistency():
    dev = _device()
    cfg3 = BiotMPM3DConfig(nx_node=12, ny_node=8, nz_node=8, n_sub=2)
    geom3 = MPMGridGeometry3D(cfg3)
    rng = np.random.default_rng(777)
    case = generate_seabed_case_3d(rng, cfg3, hard_ood=True)
    sol = solve_case_exact_mpm_3d(geom3, case)

    mpm3 = BatchedMPMBiot3D(geom3, dev)
    batch = {
        "vol_mp": torch.tensor(sol["vol_mp"][None], device=dev),
        "kr_mp": torch.tensor(sol["kr_mp"][None], device=dev),
        "mp_num": torch.tensor([sol["mp_num"]], dtype=torch.float32, device=dev),
        "me_num": torch.tensor([sol["me_num"]], dtype=torch.float32, device=dev),
        "disp_free": torch.tensor(sol["disp_free"][None], device=dev),
        "flu_free": torch.tensor(sol["flu_free"][None], device=dev),
        "active_node": torch.tensor(sol["active_node"][None], device=dev),
        "nodal_vol": torch.tensor(sol["nodal_vol"][None], device=dev),
        "fw_top": torch.tensor(sol["fw_top"][None], device=dev),
        "kx": torch.tensor([case["kx"]], dtype=torch.float32, device=dev),
        "ky": torch.tensor([case["ky"]], dtype=torch.float32, device=dev),
        "q_col": torch.tensor(sol["q_col"][None], device=dev),
    }
    pre = mpm3.precompute_batch(batch)
    u = torch.tensor(sol["u"][None], device=dev)
    v = torch.tensor(sol["v"][None], device=dev)
    w = torch.tensor(sol["w"][None], device=dev)
    q = torch.tensor(sol["q"][None], device=dev)

    r_gt = pack_complex_4(*mpm3.preconditioned_residual(u, v, w, q, batch, pre))
    r0 = pack_complex_4(
        *mpm3.preconditioned_residual(torch.zeros_like(u), torch.zeros_like(v), torch.zeros_like(w), batch["q_col"], batch, pre)
    )
    assert float(r_gt.norm() / r0.norm()) < 1e-3, "3D exact frequency MPM solution must yield near-zero P2G residual"

    # Strict 3D zero-bias fixed point & scale equivariance
    net3 = LoopedMPMOperator3D(base=6).to(dev).eval()
    torch.nn.init.normal_(net3.head.weight, std=0.05)
    with torch.no_grad():
        gates = net3.encode_material(pre["static_feats"])
        z0 = net3.apply_vcycle(torch.zeros_like(r0), gates)
        assert float(z0.abs().max()) == 0.0
        xr = torch.randn_like(r0)
        sc = 29.0
        yb = net3.apply_vcycle(xr, gates)
        rel = (net3.apply_vcycle(sc * xr, gates) - sc * yb).abs().max() / (sc * yb.abs().max()).clamp_min(1e-12)
        assert float(rel) < 5e-4, f"3D V-cycle scale equivariance error {float(rel):.2e}"

    # 3D Time-Domain consistency + particle liquefaction + MinRes + Adaptive-K + FGMRES
    tcfg3 = TimeBiotMPM3DConfig(nx_node=12, ny_node=8, nz_node=8, n_sub=2)
    tgeom3 = make_time_geometry_3d(tcfg3)
    traj = simulate_time_trajectory_exact_3d(tgeom3, tcfg3, case, n_steps=5)
    tmpm3 = BatchedTimeMPMBiot3D(tgeom3, tcfg3, dev)
    cb = {
        "vol_mp": torch.tensor(traj["vol_mp"][None], device=dev),
        "kr_mp": torch.tensor(traj["kr_mp"][None], device=dev),
        "cp_num": torch.tensor([traj["cp_num"]], dtype=torch.float32, device=dev),
        "ce_num": torch.tensor([traj["ce_num"]], dtype=torch.float32, device=dev),
        "disp_free": torch.tensor(traj["disp_free"][None], device=dev),
        "flu_free": torch.tensor(traj["flu_free"][None], device=dev),
        "active_node": torch.tensor(traj["active_node"][None], device=dev),
        "nodal_vol": torch.tensor(traj["nodal_vol"][None], device=dev),
    }

    ru_g = torch.zeros((1, tgeom3.n_mp), device=dev)
    g_g = torch.ones((1, tgeom3.n_mp), device=dev)
    dq_g = torch.zeros((1, tgeom3.n_mp), device=dev)
    for s in range(4):
        u_n = torch.tensor(traj["u_hist"][s][None], device=dev)
        v_n = torch.tensor(traj["v_hist"][s][None], device=dev)
        w_n = torch.tensor(traj["w_hist"][s][None], device=dev)
        q_n = torch.tensor(traj["q_hist"][s][None], device=dev)
        bq = tmpm3.assemble_step_rhs_from_particles(u_n, v_n, w_n, q_n, g_g, dq_g, cb)
        bq_ref = torch.tensor(traj["bq_hist"][s][None], device=dev)
        assert float((bq - bq_ref).norm() / bq_ref.norm().clamp_min(1e-12)) < 1e-5
        u1 = torch.tensor(traj["u_hist"][s + 1][None], device=dev)
        v1 = torch.tensor(traj["v_hist"][s + 1][None], device=dev)
        w1 = torch.tensor(traj["w_hist"][s + 1][None], device=dev)
        ru_g, g_g, dq_g = tmpm3.advance_liquefaction_particles(u1, v1, w1, ru_g, g_g, cb["vol_mp"])

    g_ref = torch.tensor(traj["g_hist"][4][None], device=dev)
    assert float((g_g - g_ref).abs().max()) < 1e-5, "3D GPU particle liquefaction must match exact solver"

    s = 3
    u_n = torch.tensor(traj["u_hist"][s][None], device=dev)
    v_n = torch.tensor(traj["v_hist"][s][None], device=dev)
    w_n = torch.tensor(traj["w_hist"][s][None], device=dev)
    q_n = torch.tensor(traj["q_hist"][s][None], device=dev)
    fw_n = torch.tensor(traj["fw_hist"][s][None], device=dev)
    bq_n = torch.tensor(traj["bq_hist"][s][None], device=dev)
    qd_n = torch.tensor(traj["qdir_hist"][s][None], device=dev)
    g_n = torch.tensor(traj["g_hist"][s][None], device=dev)

    dnet3 = DualLoopMPMOperator3D(base=6).to(dev).eval()
    pre_t = tmpm3.precompute_step(cb, g_n)
    u0, v0, w0, q0 = make_warm_start_3d(u_n, v_n, w_n, q_n, qd_n, cb, tmpm3.is_top)
    r_prev = float(pack_real_4(*tmpm3.preconditioned_residual(u0, v0, w0, q0, fw_n, bq_n, g_n, cb, pre_t)).norm())
    with torch.no_grad():
        states = dnet3.solve_step(tmpm3, u_n, v_n, w_n, q_n, fw_n, bq_n, qd_n, g_n, cb, pre=pre_t, steps=5, use_minres_step=True)
        for uk, vk, wk, qk in states:
            rk = float(pack_real_4(*tmpm3.preconditioned_residual(uk, vk, wk, qk, fw_n, bq_n, g_n, cb, pre_t)).norm())
            assert rk <= r_prev * 1.0001
            r_prev = rk

    _, _, _, _, ku = adaptive_looped_time_step_3d(dnet3, tmpm3, u_n, v_n, w_n, q_n, fw_n, bq_n, qd_n, g_n, cb, rel_tol=0.95, max_steps=6)
    assert int(ku.item()) >= 1
    _, fg_h = matrix_free_fgmres_time_step_3d(tmpm3, u_n, v_n, w_n, q_n, fw_n, bq_n, qd_n, g_n, cb, neural_precond=dnet3, max_iter=8)
    assert fg_h[-1] < fg_h[0]
