"""Run one of the packaged 3D MPM–Biot cases."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .inference import load_case, load_operators, solve_frequency, solve_time
from .low_permeability import solve_low_permeability, sumer_test10_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    frequency = commands.add_parser("frequency", help="Harmonic response, 20 Krylov steps")
    frequency.add_argument("--case", choices=("sun", "id", "ood"), default="sun")
    transient = commands.add_parser("time", help="Synthetic trench, 16 Krylov steps per time step")
    transient.add_argument("--steps", type=int, default=48, help="Number of time steps (default 48)")
    low = commands.add_parser("lowperm", help="Sumer Test 10 low-permeability model")
    low.add_argument("--steps", type=int, help="Number of time steps (default 224)")
    for command in (frequency, transient, low):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--output", type=Path, help="Write all fields and grid information to an NPZ")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Choose --device cpu or use a CUDA-enabled PyTorch installation.")
    if device == "cpu":
        torch.set_num_threads(1)
    if args.mode == "time" and args.steps < 1:
        parser.error("--steps must be positive for time")
    operators = load_operators(device)
    if args.mode == "frequency":
        fields = solve_frequency(operators, load_case(args.case))
    elif args.mode == "time":
        fields = solve_time(operators, n_steps=args.steps)
    else:
        spec = sumer_test10_spec()
        if args.steps is not None and not 0 <= args.steps <= spec.steps_per_wave * spec.n_waves:
            parser.error("For Sumer Test 10 choose --steps between 0 and 224.")
        fields = solve_low_permeability(spec, operators.time_model, steps=args.steps)
    summary = {
        "mode": args.mode, "device": device, "field_shape": list(fields["q"].shape),
        "max_abs_pressure_Pa": float(np.abs(fields["q"]).max() * fields["p0_pa"]),
    }
    if args.output:
        with args.output.open("wb") as stream:
            np.savez_compressed(stream, **fields)
        summary["output"] = str(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
