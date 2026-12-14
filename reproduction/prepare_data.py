"""Export the deterministic dataset recipe and rebuild the original MPM targets."""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from realistic_3d.realistic_mpm_3d import (
    RealisticFlume3DConfig, RealisticTimeFlume3DConfig, StretchedMPMGeometry3D,
    build_stretched_nodes_1d, generate_realistic_trench_case_3d,
    solve_realistic_freq_exact_3d,
)
from realistic_3d.realistic_time_mpm_3d import simulate_realistic_time_exact_3d
from realistic_3d.train_realistic_3d import pack_freq_cases, pack_time_cases

# Exact calls in train_realistic_3d.main, in the original case order.
# Fields are the sample count, generator seed and allow_uniform flag.
SPLITS = {
    "Freq_train": (56, 9111, True), "Freq_val": (8, 9212, True),
    "Freq_ID": (12, 9313, False), "Freq_HardOOD": (12, 9414, False),
    "Time_train": (24, 9511, True), "Time_val": (6, 9512, False),
    "Time_ID": (8, 9513, False), "Time_HardOOD": (8, 9614, False),
}


def config(split):
    return RealisticTimeFlume3DConfig() if split.startswith("Time") else RealisticFlume3DConfig()


def export_inputs(directory):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, (n, seed, uniform) in SPLITS.items():
        cfg = config(split)
        nodes = build_stretched_nodes_1d(cfg)
        centers = [(axis[:-1] + axis[1:]) * 0.5 for axis in nodes]
        rng = np.random.default_rng(seed)
        cases = [generate_realistic_trench_case_3d(
            rng, cfg, *centers, hard_ood="HardOOD" in split, allow_uniform=uniform,
        ) for _ in range(n)]
        np.savez_compressed(directory / (split + ".npz"),
                            **{key: np.stack([case[key] for case in cases]) for key in cases[0]})
        for i, case in enumerate(cases, start=1):
            rows.append(dict(split=split, case=i, seed=seed,
                             contrast=float(10.0 ** np.ptp(case["log10k"])),
                             **{key: value for key, value in case.items() if key != "log10k"}))
    np.savez_compressed(directory / "axes_m.npz",
                        **dict(zip(("x_node", "y_node", "z_node"), nodes)),
                        **dict(zip(("x_cell", "y_cell", "z_cell"), centers)))
    with (directory / "case_parameters.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} cases from {len(SPLITS)} splits.")


def solve(split, case, cfg, geom):
    if split.startswith("Freq"):
        sol = solve_realistic_freq_exact_3d(geom, case)
        return pack_freq_cases([case], [sol], "cpu")
    steps = cfg.n_steps_train_traj if split.endswith(("_train", "_val")) else cfg.n_steps_test_rollout
    traj = simulate_realistic_time_exact_3d(geom, cfg, case, n_steps=steps)
    return pack_time_cases([case], [traj], "cpu")


def export_targets(splits, selected, directory, inputs, *, part=None):
    directory.mkdir(parents=True, exist_ok=True)
    for split in splits:
        cfg = config(split)
        geom = StretchedMPMGeometry3D(cfg)
        count = SPLITS[split][0]
        indexes = range(1, count + 1) if selected is None else [selected]
        if part is not None:
            start, stride = part
            indexes = range(start + 1, count + 1, stride)
        if selected is not None and not 1 <= selected <= count:
            raise ValueError(f"{split} contains case numbers 1 through {count}")
        with np.load(inputs / (split + ".npz")) as data:
            fields = {name: data[name] for name in data.files}
        for i in indexes:
            path = directory / f"{split}_{i}.npz"
            if path.exists():
                print(f"Using existing {path}", flush=True)
                continue
            case = {name: values[i-1] for name, values in fields.items()}
            packed = solve(split, case, cfg, geom)
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **{name: tensor.numpy() for name, tensor in packed.items()})
            os.replace(tmp, path)
            print(f"Wrote {path}", flush=True)


def worker(task):
    splits, part, directory, inputs = task
    export_targets(splits, None, directory, inputs, part=part)


def check_inputs(directory, heldout):
    checked = 0
    for split, (n, _, _) in SPLITS.items():
        if split.endswith(("_train", "_val")):
            continue
        with np.load(directory / (split + ".npz")) as data:
            geom = StretchedMPMGeometry3D(config(split))
            cases = {name: data[name] for name in data.files}
            for i in range(n):
                case = {name: values[i] for name, values in cases.items()}
                params = geom.case_masks_and_params(case)
                with np.load(heldout / f"{split}_{i+1}.npz") as saved:
                    keys = ("kx", "ky") if split.startswith("Freq") else ("p0_pa", "period")
                    for name in (*keys, "xc", "zc"):
                        np.testing.assert_allclose(np.squeeze(saved[name]), case[name], rtol=2e-6, atol=1e-8)
                    np.testing.assert_allclose(np.squeeze(saved["kr_mp"]), np.squeeze(params["kr_mp"]),
                                               rtol=2e-6, atol=1e-8)
                checked += 1
    print(f"Validated forcing, pipe position and material-point permeability for {checked} held-out cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    inp = sub.add_parser("inputs")
    inp.add_argument("--out", type=Path, default=HERE / "inputs")
    check = sub.add_parser("check-inputs")
    check.add_argument("--inputs", type=Path, default=HERE / "inputs")
    check.add_argument("--heldout", type=Path, default=HERE.parent / "reproduction/rebuilt_targets")
    ref = sub.add_parser("targets")
    ref.add_argument("--inputs", type=Path, default=HERE / "inputs")
    ref.add_argument("--out", type=Path, default=HERE / "rebuilt_targets")
    ref.add_argument("--split", choices=[*SPLITS, "all-training-validation", "all-heldout"], required=True)
    ref.add_argument("--case", type=int, help="one-based case number (default: all cases in split)")
    ref.add_argument("--workers", type=int, default=1, help="CPU processes; each needs several GB of RAM")
    args = parser.parse_args()
    if args.action == "inputs":
        export_inputs(args.out)
    elif args.action == "check-inputs":
        check_inputs(args.inputs, args.heldout)
    else:
        splits = [s for s in SPLITS if s.endswith(("_train", "_val"))] if args.split == "all-training-validation" else [args.split]
        if args.split == "all-heldout":
            splits = [s for s in SPLITS if not s.endswith(("_train", "_val"))]
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        if args.workers == 1 or args.case is not None:
            export_targets(splits, args.case, args.out, args.inputs)
        else:
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                os.environ[name] = "1"
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                tasks = [(splits, (i, args.workers), args.out, args.inputs) for i in range(args.workers)]
                list(pool.map(worker, tasks))


if __name__ == "__main__":
    main()
