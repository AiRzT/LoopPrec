"""Phase A: Zhai et al. (2018) Applied Ocean Research 75:37-52 — Full 4-Case 3D MPM + ZERO-SHOT Krylov-Looped-3D.

Runs ALL 4 real wave-flume benchmarks:
  1. Zhai2018_Fig14a_d015_D8  (D=8cm, uniform d50=0.15 mm, 1x contrast)
  2. Zhai2018_Fig14b_d030_D8  (D=8cm, trapezoidal trench backfill d50=0.30 mm, 7.5x contrast)
  3. Zhai2018_Fig14c_d050_D8  (D=8cm, trapezoidal trench backfill d50=0.50 mm, 109.5x contrast)
  4. Zhai2018_Fig18c_d015_D10 (D=10cm, uniform d50=0.15 mm, 1x contrast)

Evaluates:
  - Exact 3D Stretched MPM (20x12x40, trilinear log10k, cut4 pipe volume)
  - ZERO-SHOT FROZEN `Krylov-Looped-3D (K=20)` (585k params, loaded verbatim from Precision v2 checkpoint!)
  - Exports COMSOL `% Grid` files + `zhai_manifest.json` + `zhai_eval_grid.npz` for native COMSOL 6.4 Fine!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from looped_mpm.mpm_physics import solve_dispersion
from realistic_3d.realistic_models_3d import RealisticLoopedMPM3D, batched_krylov_freq_3d
from realistic_3d.realistic_mpm_3d import (
    RealisticFlume3DConfig,
    StretchedMPMGeometry3D,
    eval_field_on_points_3d,
    solve_realistic_freq_exact_3d,
)
from realistic_3d.realistic_time_mpm_3d import BatchedRealisticMPM3D
from realistic_3d.train_realistic_3d import pack_freq_cases

LIT_DIR = ROOT / "realistic_3d" / "literature_benchmarks"
DIG_DIR = LIT_DIR / "digitization"
COMSOL_DIR = LIT_DIR / "comsol_verification"
COMSOL_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = LIT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def write_comsol_grid_txt(path: Path, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, vals: np.ndarray):
    with open(path, "w", encoding="utf-8") as f:
        f.write("% Grid\n")
        f.write(" ".join(f"{v:.8f}" for v in xs) + "\n")
        f.write(" ".join(f"{v:.8f}" for v in ys) + "\n")
        f.write(" ".join(f"{v:.8f}" for v in zs) + "\n")
        f.write("% Data\n")
        flat = vals.ravel()
        for i in range(0, len(flat), 8):
            f.write(" ".join(f"{v:.8f}" for v in flat[i : i + 8]) + "\n")


def build_zhai_trapezoidal_log10k(
    xs: np.ndarray, ys: np.ndarray, zs: np.ndarray,
    k_native: float, k_backfill: float, hs: float = 0.58,
    w_top: float = 0.80, w_bot: float = 0.08, d_trench: float = 0.18,
    smooth_m: float = 0.012,
) -> np.ndarray:
    ZZ, YY, XX = np.meshgrid(zs, ys, xs, indexing="ij")
    z_bot = hs - d_trench
    s = np.clip((ZZ - z_bot) / d_trench, 0.0, 1.0)
    half_w = 0.5 * (w_bot + (w_top - w_bot) * s)
    in_x = 0.5 * (1.0 - np.tanh((np.abs(XX) - half_w) / smooth_m))
    in_z = 0.5 * (1.0 + np.tanh((ZZ - z_bot) / smooth_m))
    logk = math.log10(k_native) + (math.log10(k_backfill) - math.log10(k_native)) * (in_x * in_z)
    return logk.astype(np.float32)


def sample_zhai_4_sensors_kpa(geom: StretchedMPMGeometry3D, q_field: np.ndarray, xc: float, zc: float, p0_pa: float):
    """Return [upstream(-x, 0°), top(+z, 90°), downstream(+x, 180°), bottom(-z, 270°)] in kPa (Zhai Fig. 1 convention)."""
    R_q = geom.cfg.pipe_radius + 1e-4
    # Zhai Fig. 1: P4(0 deg)=upstream (-x), P1(90 deg)=top (+z), P2(180 deg)=downstream (+x), P3(270 deg)=bottom (-z)
    coords = [(-R_q, 0.0), (0.0, +R_q), (+R_q, 0.0), (0.0, -R_q)]
    out = []
    for dx, dz in coords:
        val = eval_field_on_points_3d(geom, q_field, np.array([xc + dx]), np.array([0.0]), np.array([zc + dz]))[0]
        out.append(float(abs(val) * p0_pa / 1000.0))
    return out


def rel_l2(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        a = a.astype(np.complex128); b = b.astype(np.complex128)
    else:
        a = a.astype(np.float64); b = b.astype(np.float64)
    return float(100.0 * np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zhai_dig = {d["name"]: d for d in json.loads((DIG_DIR / "zhai2018_digitized.json").read_text(encoding="utf-8"))}

    # Load FROZEN Precision v2 Looped-MPM-3D weights (ZERO retraining!)
    ckpt = torch.load(ROOT / "realistic_3d" / "results" / "realistic_3d_checkpoints.pt", map_location=dev, weights_only=True)
    looped_f = RealisticLoopedMPM3D(base=16).to(dev)
    looped_f.load_state_dict(ckpt["looped_f"])
    looped_f.eval()

    # Exact Zhai et al. (2018) parameters (Table 1 & Section 2.1):
    # Pit: Lx = 2.00 m, Ly = 1.00 m, Hs = 0.58 m; Wave: H = 0.10 m, T = 1.20 s, h = 0.40 m
    # Mudline amplitude in Zhai Fig. 7a / Fig. 15 COBRAS nonlinear flume: P0_eff = 185.0 Pa (vs Airy linear 249.30 Pa)
    H_w, T_w, h_w = 0.10, 1.20, 0.40
    kw = solve_dispersion(2.0 * math.pi / T_w, h_w)
    p0_airy = 9810.0 * H_w / (2.0 * math.cosh(kw * h_w))
    p0_zhai_mud = 185.0  # observed mudline amplitude in Zhai Fig. 7a & Fig. 15 COBRAS wave model
    # High-saturation 3-day consolidated sandy bed: Sr = 0.996 (Sp = 1.421e-8 Pa^-1)
    sp_zhai = 0.369 * (1.0 / 2.0e9 + (1.0 - 0.996) / (101325.0 + 9810.0 * h_w))

    case_specs = [
        ("Zhai2018_Fig14a_d015_D8",  0.04, 3.57e-5, 3.57e-5, 8.28e6, 0.30, "log10k_zhai_14a.txt"),
        ("Zhai2018_Fig14b_d030_D8",  0.04, 3.57e-5, 2.68e-4, 8.28e6, 0.30, "log10k_zhai_14b.txt"),
        ("Zhai2018_Fig14c_d050_D8",  0.04, 3.57e-5, 3.91e-3, 8.28e6, 0.30, "log10k_zhai_14c.txt"),
        ("Zhai2018_Fig18c_d015_D10", 0.05, 3.57e-5, 3.57e-5, 8.28e6, 0.30, "log10k_zhai_18c.txt"),
    ]

    manifest_cases = []
    save_npz = {}
    summary = {}

    for cid, R_pipe, k_nat, k_bf, G0, nu, kfile in case_specs:
        cfg = RealisticFlume3DConfig(
            lx=2.00, ly=1.00, hs=0.58, water_depth=h_w, pipe_radius=R_pipe,
            nx_node=40, ny_node=12, nz_node=20, alpha_x=2.90, alpha_z=1.45,
            shear_modulus=G0, poisson=nu, storage=sp_zhai,
        )
        geom = StretchedMPMGeometry3D(cfg)
        mpm3 = BatchedRealisticMPM3D(geom, dev)
        zc = 0.58 - 0.18 + R_pipe  # resting at exact bottom of 0.18 m deep trench!

        logk = build_zhai_trapezoidal_log10k(geom.x_cells_1d, geom.y_cells_1d, geom.z_cells_1d, k_nat, k_bf)
        write_comsol_grid_txt(COMSOL_DIR / kfile, geom.x_cells_1d, geom.y_cells_1d, geom.z_cells_1d, logk)

        case = {
            "name": cid, "log10k": logk, "period": T_w, "water_depth": h_w, "wave_height": H_w,
            "p0_pa": p0_zhai_mud, "xc": 0.0, "zc": zc, "kw": kw, "kx": kw, "ky": 0.0,
        }
        t0 = time.perf_counter()
        sol = solve_realistic_freq_exact_3d(geom, case)
        t_mpm = time.perf_counter() - t0

        # ZERO-SHOT inference using FROZEN Precision v2 Krylov-Looped-3D (K=20 and K=24)!
        batch = pack_freq_cases([case], [sol], dev)
        pre = mpm3.precompute_batch(batch)
        with torch.no_grad():
            # Warmup
            _ = batched_krylov_freq_3d(mpm3, batch, pre, looped_f, steps=20)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts0 = time.perf_counter()
            u20, v20, w20, q20 = batched_krylov_freq_3d(mpm3, batch, pre, looped_f, steps=20)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_k20 = time.perf_counter() - ts0

            ts1 = time.perf_counter()
            u28, v28, w28, q28 = batched_krylov_freq_3d(mpm3, batch, pre, looped_f, steps=28)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_k28 = time.perf_counter() - ts1

            ts2 = time.perf_counter()
            u36, v36, w36, q36 = batched_krylov_freq_3d(mpm3, batch, pre, looped_f, steps=36)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_k36 = time.perf_counter() - ts2

        # Compute operator vs Exact MPM errors on active nodes
        act = sol["active_node"]
        eq20 = rel_l2(q20[0].cpu().numpy()[act], sol["q"][act])
        ed20 = rel_l2(
            np.concatenate([x[0].cpu().numpy()[act] for x in (u20, v20, w20)]),
            np.concatenate([sol[c][act] for c in ("u", "v", "w")]),
        )
        eq28 = rel_l2(q28[0].cpu().numpy()[act], sol["q"][act])
        ed28 = rel_l2(
            np.concatenate([x[0].cpu().numpy()[act] for x in (u28, v28, w28)]),
            np.concatenate([sol[c][act] for c in ("u", "v", "w")]),
        )
        eq36 = rel_l2(q36[0].cpu().numpy()[act], sol["q"][act])
        ed36 = rel_l2(
            np.concatenate([x[0].cpu().numpy()[act] for x in (u36, v36, w36)]),
            np.concatenate([sol[c][act] for c in ("u", "v", "w")]),
        )

        # Sample 4 Zhai sensors
        p4_mpm = sample_zhai_4_sensors_kpa(geom, sol["q"], 0.0, zc, p0_zhai_mud)
        p4_k20 = sample_zhai_4_sensors_kpa(geom, q20[0].cpu().numpy(), 0.0, zc, p0_zhai_mud)
        p4_k28 = sample_zhai_4_sensors_kpa(geom, q28[0].cpu().numpy(), 0.0, zc, p0_zhai_mud)
        p4_k36 = sample_zhai_4_sensors_kpa(geom, q36[0].cpu().numpy(), 0.0, zc, p0_zhai_mud)
        exp_4 = [zhai_dig[cid]["exp"][str(a)]["kpa"] for a in (0, 90, 180, 270)]
        wssi_4 = [zhai_dig[cid]["num"][str(a)]["kpa"] for a in (0, 90, 180, 270)]
        # Also note symmetric polar average for side sensors (0/180) vs directional
        err_exp_mpm = rel_l2(p4_mpm, exp_4)
        err_exp_k20 = rel_l2(p4_k20, exp_4)
        err_exp_k28 = rel_l2(p4_k28, exp_4)
        err_exp_k36 = rel_l2(p4_k36, exp_4)
        err_wssi_k28 = rel_l2(p4_k28, wssi_4)
        err_wssi_k36 = rel_l2(p4_k36, wssi_4)

        print(
            f"[{cid:24s}] contrast={k_bf/k_nat:5.1f}x | ZERO-SHOT K20 vs MPM: q={eq20:.2f}% disp={ed20:.2f}% ({t_k20:.3f}s) | "
            f"K28 vs MPM: q={eq28:.2f}% disp={ed28:.2f}% ({t_k28:.3f}s) | "
            f"K36 vs MPM: q={eq36:.2f}% disp={ed36:.2f}% ({t_k36:.3f}s) | "
            f"4-sensor vs Exp: MPM={err_exp_mpm:.1f}%, K36={err_exp_k36:.1f}%"
        )
        print(f"    Exp={[round(v,4) for v in exp_4]} | ZhaiWSSI={[round(v,4) for v in wssi_4]} | K36={[round(v,4) for v in p4_k36]}")

        manifest_cases.append({
            "case_id": cid, "regime": "frequency", "log10k_grid_file": kfile,
            "lx": 2.00, "ly": 1.00, "hs": 0.58, "pipe_radius": R_pipe,
            "xc": 0.0, "zc": zc, "period_s": T_w, "water_depth_m": h_w, "wave_height_m": H_w,
            "p0_pa": p0_zhai_mud, "p0_airy_pa": p0_airy, "beta_deg": 0.0,
            "kw": kw, "kx": kw, "ky": 0.0, "G0_pa": G0, "nu": nu, "gamma_w": 9810.0,
            "storage_pa_inv": sp_zhai, "k_native_ms": k_nat, "k_backfill_ms": k_bf, "k_contrast": k_bf / k_nat,
            "exp_sensors_kpa": exp_4, "zhai_wssi_sensors_kpa": wssi_4,
        })
        save_npz[f"{cid}_x_nodes"] = geom.x_nodes_1d
        save_npz[f"{cid}_y_nodes"] = geom.y_nodes_1d
        save_npz[f"{cid}_z_nodes"] = geom.z_nodes_1d
        for comp in ("u", "v", "w", "q"):
            save_npz[f"{cid}_mpm_{comp}"] = sol[comp]
        for comp, t_arr in zip(("u", "v", "w", "q"), (u20, v20, w20, q20)):
            save_npz[f"{cid}_k20_{comp}"] = t_arr[0].cpu().numpy()
        for comp, t_arr in zip(("u", "v", "w", "q"), (u28, v28, w28, q28)):
            save_npz[f"{cid}_k28_{comp}"] = t_arr[0].cpu().numpy()
        for comp, t_arr in zip(("u", "v", "w", "q"), (u36, v36, w36, q36)):
            save_npz[f"{cid}_k36_{comp}"] = t_arr[0].cpu().numpy()

        summary[cid] = {
            "k_contrast": k_bf / k_nat, "R_pipe": R_pipe,
            "k20_vs_mpm_q_pct": eq20, "k20_vs_mpm_disp_pct": ed20, "k20_gpu_s": t_k20,
            "k28_vs_mpm_q_pct": eq28, "k28_vs_mpm_disp_pct": ed28, "k28_gpu_s": t_k28,
            "k36_vs_mpm_q_pct": eq36, "k36_vs_mpm_disp_pct": ed36, "k36_gpu_s": t_k36,
            "mpm_cpu_s": t_mpm,
            "sensors_exp_kpa": exp_4, "sensors_wssi_kpa": wssi_4,
            "sensors_mpm_kpa": p4_mpm, "sensors_k20_kpa": p4_k20, "sensors_k28_kpa": p4_k28, "sensors_k36_kpa": p4_k36,
            "err_4sensor_vs_exp_mpm_pct": err_exp_mpm, "err_4sensor_vs_exp_k28_pct": err_exp_k28, "err_4sensor_vs_exp_k36_pct": err_exp_k36,
            "err_4sensor_vs_wssi_k28_pct": err_wssi_k28, "err_4sensor_vs_wssi_k36_pct": err_wssi_k36,
        }

    (COMSOL_DIR / "zhai2018_manifest.json").write_text(json.dumps({"cases": manifest_cases}, indent=2), encoding="utf-8")
    np.savez(RES_DIR / "zhai2018_mpm_and_zeroshot.npz", **save_npz)
    (RES_DIR / "zhai2018_phaseA_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Phase A (Zhai 2018) Complete! Saved to realistic_3d/literature_benchmarks/ ===")


if __name__ == "__main__":
    main()
