"""Check the exact solver input files stored alongside the three-level COMSOL replay.

The FE sampling grid and conductivity fields are fixed independently of the
20 x 12 x 40 MPM grid. Regenerating them from a current training config would
change the comparison. Use train_realistic_3d for the direct MPM solutions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def export_comsol_grid_txt(path: Path, field_zyx: np.ndarray, x_1d: np.ndarray, y_1d: np.ndarray, z_1d: np.ndarray):
    """Export 3D field [nz, ny, nx] in COMSOL 6.4 % Grid format (x, y, z axes; z slices of ny rows x nx cols)."""
    lines = [
        "% Grid",
        " ".join(f"{v:.8f}" for v in x_1d),
        " ".join(f"{v:.8f}" for v in y_1d),
        " ".join(f"{v:.8f}" for v in z_1d),
        "% Data",
    ]
    nz, ny, _ = field_zyx.shape
    for iz in range(nz):
        for iy in range(ny):
            lines.append(" ".join(f"{v:.8e}" for v in field_zyx[iz, iy]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    folder = Path(__file__).resolve().with_name("comsol_verification")
    archived = json.loads((folder / "comsol_mesh_sensitivity.json").read_text(encoding="utf8"))
    inputs = archived["inputs_sha256"]
    for name, expected in inputs.items():
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"File differs from archived solver input: {name}")
    print(f"Verified {len(inputs)} COMSOL input files.")


if __name__ == "__main__":
    main()
