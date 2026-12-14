"""Evaluate test-time Krylov compute scaling (Freq K=16/20, Time K=12/16) with frozen Precision v2 weights.

Updates `realistic_3d/results/realistic_3d_metrics.json` and `realistic_3d/results/realistic_3d_operator_preds.npz`
with the complete scaling curves using the exact same seeded held-out splits and COMSOL benchmarks.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from realistic_3d.realistic_models_3d import (
    RealisticDualLoopMPM3D,
    RealisticLoopedMPM3D,
    batched_krylov_freq_3d,
)
from realistic_3d.realistic_mpm_3d import (
    RealisticFlume3DConfig,
    RealisticTimeFlume3DConfig,
    StretchedMPMGeometry3D,
)
from realistic_3d.realistic_time_mpm_3d import (
    BatchedRealisticMPM3D,
    BatchedRealisticTimeMPM3D,
    simulate_realistic_time_exact_3d,
)
from realistic_3d.train_realistic_3d import (
    COMSOL_DIR,
    OUT_DIR,
    _freq_worker,
    build_freq_split,
    build_time_split,
    eval_freq,
    eval_time,
    load_comsol_benchmark_case,
    pack_freq_cases,
    pack_time_cases,
    sub,
)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(OUT_DIR / "realistic_3d_checkpoints.pt", map_location=dev, weights_only=True)
    metrics = json.loads((OUT_DIR / "realistic_3d_metrics.json").read_text(encoding="utf-8"))
    preds = dict(np.load(OUT_DIR / "realistic_3d_operator_preds.npz"))
    manifest = {c["case_id"]: c for c in json.loads((COMSOL_DIR / "cases_manifest.json").read_text())["cases"]}

    fcfg = RealisticFlume3DConfig(); tcfg = RealisticTimeFlume3DConfig()
    fgeom = StretchedMPMGeometry3D(fcfg); tgeom = StretchedMPMGeometry3D(tcfg)
    mpm3 = BatchedRealisticMPM3D(fgeom, dev); tmpm3 = BatchedRealisticTimeMPM3D(tgeom, tcfg, dev)

    looped_f = RealisticLoopedMPM3D(base=16).to(dev)
    looped_f.load_state_dict(ckpt["looped_f"]); looped_f.eval()
    dl_t = RealisticDualLoopMPM3D(base=16).to(dev)
    dl_t.load_state_dict(ckpt["dl_t"]); dl_t.eval()

    print("[1/2] Evaluating Freq Krylov K=16 & K=20 on held-out Freq_ID (12), Freq_HardOOD (12) + 3 COMSOL cases...", flush=True)
    f_id = build_freq_split(fcfg, fgeom, 12, seed=9313, hard_ood=False, allow_uniform=False, device=dev)
    f_ood = build_freq_split(fcfg, fgeom, 12, seed=9414, hard_ood=True, allow_uniform=False, device=dev)
    c_sun = load_comsol_benchmark_case(manifest["Sun2019_Test10"])
    c_cid = load_comsol_benchmark_case(manifest["Trench3D_ID_Oblique"])
    c_cood = load_comsol_benchmark_case(manifest["Trench3D_HardOOD_Oblique"])
    with ProcessPoolExecutor(max_workers=3) as ex:
        s_sun, s_cid, s_cood = list(ex.map(_freq_worker, [(fcfg, c_sun), (fcfg, c_cid), (fcfg, c_cood)]))
    f_sun = pack_freq_cases([c_sun], [s_sun], dev)
    f_cid = pack_freq_cases([c_cid], [s_cid], dev)
    f_cood = pack_freq_cases([c_cood], [s_cood], dev)

    for tag, sp_d in [("Freq_ID", f_id), ("Freq_HardOOD", f_ood), ("Sun2019_Test10", f_sun), ("COMSOL_TrenchID", f_cid), ("COMSOL_TrenchOOD", f_cood)]:
        # Warm up GPU once
        _ = eval_freq(looped_f, mpm3, sp_d, steps=16, mode="krylov")
        metrics["freq"][tag]["Krylov-Looped-3D-K16"] = eval_freq(looped_f, mpm3, sp_d, steps=16, mode="krylov")
        metrics["freq"][tag]["Krylov-Looped-3D-K20"] = eval_freq(looped_f, mpm3, sp_d, steps=20, mode="krylov")
        print(f"  {tag:18s} K20: q={metrics['freq'][tag]['Krylov-Looped-3D-K20']['q_pct']:.2f}% u={metrics['freq'][tag]['Krylov-Looped-3D-K20']['u_pct']:.2f}% ({metrics['freq'][tag]['Krylov-Looped-3D-K20']['batch_seconds']:.3f}s)", flush=True)

    with torch.no_grad():
        for pfx, sp_d in [("sun", f_sun), ("id", f_cid), ("ood", f_cood)]:
            b0 = sub(sp_d, torch.tensor([0], device=dev))
            p0 = mpm3.precompute_batch(b0)
            k20 = batched_krylov_freq_3d(mpm3, b0, p0, looped_f, steps=20)
            for comp, arr in zip(("u", "v", "w", "q"), k20):
                preds[f"{pfx}_k20_{comp}"] = arr[0].cpu().numpy()

    del f_id, f_ood, f_sun, f_cid, f_cood
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print("[2/2] Evaluating Time Krylov K=12 & K=16 on held-out Time_ID (8), Time_HardOOD (8) + COMSOL Sumer...", flush=True)
    t_id = build_time_split(tcfg, tgeom, 8, tcfg.n_steps_test_rollout, seed=9513, hard_ood=False, allow_uniform=False, device=dev)
    t_ood = build_time_split(tcfg, tgeom, 8, tcfg.n_steps_test_rollout, seed=9614, hard_ood=True, allow_uniform=False, device=dev)
    c_sumer = load_comsol_benchmark_case(manifest["Sumer2006_Trench3D_Time"])
    s_sumer = simulate_realistic_time_exact_3d(tgeom, tcfg, c_sumer, n_steps=tcfg.n_steps_test_rollout)
    t_sumer = pack_time_cases([c_sumer], [s_sumer], dev)

    for tag, sp_d in [("Time_ID", t_id), ("Time_HardOOD", t_ood), ("COMSOL_SumerTime", t_sumer)]:
        is_sumer = (tag == "COMSOL_SumerTime")
        r_k12 = eval_time("dualloop", dl_t, tmpm3, sp_d, inner_steps=12, mode="krylov", return_case0=is_sumer)
        r_k16 = eval_time("dualloop", dl_t, tmpm3, sp_d, inner_steps=16, mode="krylov", return_case0=is_sumer)
        if is_sumer:
            for kname, rd in [("k12", r_k12), ("k16", r_k16)]:
                for fkey in ("_u", "_v", "_w", "_q"):
                    preds[f"time_{kname}{fkey}"] = rd.pop(fkey)
        metrics["time"][tag]["Krylov-DualLoop-3D-K12"] = r_k12
        metrics["time"][tag]["Krylov-DualLoop-3D-K16"] = r_k16
        print(f"  {tag:18s} K16: q={r_k16['q_full_pct']:.2f}% extrap={r_k16['q_extrap_pct']:.2f}% u={r_k16['u_full_pct']:.2f}% ({r_k16['rollout_seconds']:.2f}s)", flush=True)

    np.savez(OUT_DIR / "realistic_3d_operator_preds.npz", **preds)
    (OUT_DIR / "realistic_3d_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("=== Scaling evaluation saved! ===", flush=True)


if __name__ == "__main__":
    main()
