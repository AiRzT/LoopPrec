"""Read the exported fields and compare their independent NumPy scores to the archived GPU replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def errors(pred, ref, method, transient):
    """Active-node, full-series pressure and vector displacement relative L2 in percent."""
    d2, r2 = {}, {}
    active = ref["active_node"][0]
    dtype = np.float64 if transient else np.complex128
    for component in "uvwq":
        reference = ref[f"{component}_hist"][0, 1:] if transient else ref[component][0]
        value = pred[f"{method}_{component}"]
        if reference.shape != value.shape or reference.dtype != value.dtype:
            raise ValueError(f"{method} {component}: shapes or dtypes disagree with the reference")
        a = reference[..., active].astype(dtype)
        b = value[..., active].astype(dtype)
        diff = b - a
        d2[component] = np.vdot(diff, diff).real
        r2[component] = np.vdot(a, a).real
    pressure = 100.0 * np.sqrt(d2["q"] / max(1e-12, r2["q"]))
    displacement = 100.0 * np.sqrt(sum(d2[x] for x in "uvw") / max(1e-12, sum(r2[x] for x in "uvw")))
    return pressure, displacement


def compare(fields):
    root = HERE.parent
    original = json.loads((HERE / "heldout_cuda.json").read_bytes())
    rows = []
    for split, group in original.items():
        for i, _ in enumerate(group["main"], start=1):
            name = f"{split}_{i}.npz"
            with np.load(root / "reproduction/rebuilt_targets" / name) as ref, np.load(fields / name) as pred:
                for method in ("main", "singlepass"):
                    p, u = errors(pred, ref, method, split.startswith("Time"))
                    p_old, u_old = group[method][i - 1]
                    rows.append(dict(split=split, case=i, method=method,
                                     pressure_pct=p, displacement_pct=u,
                                     archived_pressure_pct=p_old, archived_displacement_pct=u_old,
                                     pressure_delta_pp=p-p_old, displacement_delta_pp=u-u_old))
    if not all(np.isfinite([r["pressure_pct"], r["displacement_pct"]]).all() for r in rows):
        raise ValueError("Nonfinite scores")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, default=HERE / "fields")
    parser.add_argument("--output", type=Path, help="Optional per-case CSV path")
    args = parser.parse_args()
    rows = compare(args.fields)
    if args.output:
        with args.output.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for method in ("main", "singlepass"):
        v = [r for r in rows if r["method"] == method]
        deltas = [abs(r[field + "_delta_pp"]) for r in v for field in ("pressure", "displacement")]
        counts = sum(format(r[field + "_pct"], ".3f") == format(r["archived_" + field + "_pct"], ".3f")
                     for r in v for field in ("pressure", "displacement"))
        print(f"{method}: max absolute difference {max(deltas):.9g} percentage points; "
              f"{counts}/{len(deltas)} individual scores agree at three decimals")


if __name__ == "__main__":
    main()
