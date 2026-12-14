"""Recompute the 840-fold trench ablation with the archived frequency checkpoint.

Run with python -B cmame_revision/extract_ablation.py in the simulation project.
The figure package contains the output fields so plotting does not require Torch.
Arrays use [z, y, x]. The soil mask excludes the pipe interior. All solutions
are complex phasors with q=p/P0 and (u,v,w)=G0/P0 times physical displacement.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from realistic_3d import run_ablation_3d as ab


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("PyTorch", torch.__version__, device)
    results = ROOT / "realistic_3d/results"
    fem = ROOT / "realistic_3d/comsol_verification"
    ckpt = torch.load(results / "realistic_3d_checkpoints.pt", map_location=device, weights_only=True)
    geom = ab.StretchedMPMGeometry3D(ab.RealisticFlume3DConfig(**ckpt["fcfg"]))
    mpm = ab.BatchedRealisticMPM3D(geom, device)
    network = ab.RealisticLoopedMPM3D(base=16).to(device).eval()
    network.load_state_dict(ckpt["looped_f"])
    cases = json.loads((fem / "cases_manifest.json").read_text(encoding="utf-8"))["cases"]
    meta = next(c for c in cases if c["case_id"] == "Trench3D_HardOOD_Oblique")
    case = ab.tr.load_comsol_benchmark_case(meta)
    batch = ab.build_single_freq_batch(geom, case, device)
    pre = mpm.precompute_batch(batch)
    with np.load(fem / "eval_grid.npz") as grid:
        coords = {f"{axis}_nodes": grid[f"{axis}_nodes"] for axis in "zyx"}
    z, _, x = np.meshgrid(*coords.values(), indexing="ij")
    mask = np.hypot(x - meta["xc"], z - meta["zc"]) >= meta["pipe_radius"]
    data = dict(coords, mask=mask, steps=20)
    for key in ("xc", "zc", "pipe_radius", "p0_pa", "G0_pa", "k_contrast", "beta_deg"):
        data[key] = meta[key]
    with np.load(fem / "comsol_results.npz") as reference:
        for key in "uvwq":
            data[f"comsol_{key}"] = reference[f"ood_fine_{key}"]

    # Match suite 1 of realistic_3d/run_ablation_3d.py with the same frozen weights.
    variants = {
        "full": ("Full Krylov-Looped-3D (K=20", ab.batched_krylov_freq_3d(
            mpm, batch, pre, network, steps=20)),
        "nofilm": ("w/o Material FiLM", ab.batched_krylov_freq_3d(
            mpm, batch, pre, ab.ZeroFiLMLoopedWrapper(network), steps=20)),
        "minres": ("w/o Krylov (1D-MinRes", network(
            mpm, batch, pre, steps=20, use_minres_step=True)[-1]),
        "jacobi": ("w/o Neural Precond", ab.realistic_fgmres_freq_3d(
            mpm, batch, neural_precond=None, max_iter=20, rel_tol=0.0)[0]),
    }
    report = json.loads((results / "ablation/ablation_3d_results.json").read_text(encoding="utf-8"))
    baseline = report["suite1_freq_component_ablation"]["Trench3D_HardOOD_840x"]
    for tag, (prefix, fields) in variants.items():
        for key, field in zip("uvwq", fields):
            data[f"{tag}_{key}"] = ab.tr.project_field_to_eval_grid(geom, field[0].cpu().numpy(), coords)
        previous = next(v for k, v in baseline.items() if k.startswith(prefix))
        for label, components in [("q_pct", "q"), ("disp_pct", "uvw")]:
            def concatenate(source):
                return np.stack([data[f"{source}_{c}"][mask] for c in components])
            value = ab.rel_l2(concatenate(tag), concatenate("comsol"))
            print(tag, label, f"{value:.7f}", "archived", previous[label], flush=True)
            # Check for gross disagreement. Preserve rerun values without rounding to archival figures.
            assert abs(value - previous[label]) < .05, (tag, label, value)
            data[f"{tag}_{label}"] = value
    print("Soil samples", mask.sum(), "of", mask.size)
    np.savez_compressed(ROOT / "manuscript/figure_data/ablation_fields.npz", **data)


if __name__ == "__main__":
    main()
