"""Re-run the frozen models in the four original held-out evaluation batches."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import FunctionType

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
from realistic_3d import train_realistic_3d as tr


SPLITS = {"Freq_ID": 12, "Freq_HardOOD": 12, "Time_ID": 8, "Time_HardOOD": 8}
FIELDS = ("u", "v", "w", "q")


def read_batch(split, count, device):
    rows = []
    for i in range(1, count + 1):
        with np.load(PROJECT / "reproduction/rebuilt_targets" / f"{split}_{i}.npz", allow_pickle=False) as data:
            rows.append({k: torch.as_tensor(data[k], device=device) for k in data.files})
    return {k: torch.cat([row[k] for row in rows]) for k in rows[0]}


def time_fields(operator, model, batch, kind):
    # The original evaluator scores all 48 noninitial fields at the end of its rollout.
    # Observe the exact arrays passed to its two metrics. The cloned function shares
    # its original bytecode; only its metric callbacks are local to this invocation.
    captured = {}
    steps = batch["fw_hist"].shape[1]

    def pressure(prediction, reference, mask):
        if prediction.shape[1] == steps:
            captured["q"] = prediction
        return tr.rel_r(prediction, reference, mask)

    def displacement(u, v, w, ug, vg, wg, mask):
        captured.update(u=u, v=v, w=w)
        return tr.rel_vr(u, v, w, ug, vg, wg, mask)

    evaluator = tr.eval_time.__wrapped__
    namespace = dict(evaluator.__globals__, rel_r=pressure, rel_vr=displacement)
    observe = FunctionType(evaluator.__code__, namespace, evaluator.__name__, evaluator.__defaults__, evaluator.__closure__)
    if kind == "dualloop":
        observe(kind, model, operator, batch, inner_steps=16, mode="krylov")
    else:
        observe(kind, model, operator, batch, inner_steps=1, mode="minres")
    assert set(captured) == set(FIELDS) and captured["q"].shape[1] == 48
    return captured


def get_predictions(split, batch, op, models):
    if split.startswith("Time"):
        return {
            "main": time_fields(op, models["dl_t"], batch, "dualloop"),
            "singlepass": time_fields(op, models["sp4_t"], batch, "single_imp"),
        }
    pre = op.precompute_batch(batch)
    main = tr.batched_krylov_freq_3d(op, batch, pre, models["looped_f"], steps=20)
    singlepass = models["sp4_f"](op, batch, pre, steps=1)[-1]
    return {key: dict(zip(FIELDS, result, strict=True)) for key, result in (("main", main), ("singlepass", singlepass))}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Destination for reconstructed case NPZs")
    parser.add_argument("--device", default="cuda", help="Original evaluation used CUDA")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    weight_path = PROJECT / "realistic_3d/results/realistic_3d_checkpoints.pt"
    ck = torch.load(weight_path, map_location="cpu", weights_only=True)
    fc, tc = tr.RealisticFlume3DConfig(**ck["fcfg"]), tr.RealisticTimeFlume3DConfig(**ck["tcfg"])
    f = tr.BatchedRealisticMPM3D(tr.StretchedMPMGeometry3D(fc), device)
    t = tr.BatchedRealisticTimeMPM3D(tr.StretchedMPMGeometry3D(tc), tc, device)
    models = {"looped_f": tr.RealisticLoopedMPM3D(base=16), "dl_t": tr.RealisticDualLoopMPM3D(base=16),
              "sp4_f": tr.RealisticSinglePassUNet3D(base=22), "sp4_t": tr.RealisticSinglePassImp3D(base=22)}
    for key, model in models.items():
        model.load_state_dict(ck[key])
        model.to(device).eval()
    with torch.inference_mode():
        for split, count in SPLITS.items():
            b = read_batch(split, count, device)
            predictions = get_predictions(split, b, t if split.startswith("Time") else f, models)
            host = {f"{method}_{k}": tensor.cpu().numpy()
                    for method, fields in predictions.items() for k, tensor in fields.items()}
            for i in range(count):
                path = out / f"{split}_{i+1}.npz"
                temp = path.with_suffix(".partial.npz")
                np.savez_compressed(temp, **{k: array[i] for k, array in host.items()})
                temp.replace(path)
            print(f"Saved {count} {split} cases.", flush=True)
            del b, predictions, host
    provenance = {
        "origin": "Fresh predictions from the frozen checkpoint", "batch_sizes": SPLITS,
        "torch": str(torch.__version__), "cuda_toolkit": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "weights_sha256": digest(weight_path), "model_keys_used": list(models),
        "reference_archive": "reproduction/rebuilt_targets", "metrics_archive": "reproduction/heldout_cuda.json",
        "metric_archive_sha256": digest(HERE / "heldout_cuda.json"),
    }
    (out / "run.json").write_text(json.dumps(provenance, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
