"""Prepare the supplied coordinates and launch the native COMSOL 6.4 compiler and solver."""
import argparse
import json
import subprocess
from os import environ
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"

BIN = Path(environ.get("COMSOL_BIN", ""))
TAGS = ("sun", "id", "ood", "time")
TIERS = ("coarse", "medium", "fine")
CASES = dict(zip(TAGS, json.loads((ROOT / "cases_manifest.json").read_text())["cases"], strict=True))


def coordinates(case, tag):
    with np.load(ROOT / "eval_grid.npz") as grid:
        z, y, x = np.meshgrid(grid["z_nodes"], grid["y_nodes"], grid["x_nodes"], indexing="ij")
        mask = (x - case["xc"]) ** 2 + (z - case["zc"]) ** 2 >= case["pipe_radius"] ** 2
        volume = np.column_stack((x[mask], y[mask], z[mask]))
        angle, section = np.meshgrid(np.deg2rad(grid["theta_wall_deg"]), grid["y_sec"])
        ring_r = case["pipe_radius"] + 1e-4

        def ring(a, ys):
            return np.column_stack(((case["xc"] - ring_r * np.cos(a)).ravel(),
                                    ys.ravel(), (case["zc"] + ring_r * np.sin(a)).ravel()))

        parts = [volume, ring(angle, section)]
        if tag == "sun":
            parts.append(ring(np.deg2rad(grid["sun_sensor_angles_deg"]), np.zeros(8)))
        return np.concatenate(parts), mask


def prepare():
    for name in ("inputs", "raw", "logs", "prefs", "tmp"):
        (WORK / name).mkdir(parents=True, exist_ok=True)
    (WORK / "prefs/comsol.prefs").write_text("security.external.filepermission=full\n", encoding="ascii")
    for tag, case in CASES.items():
        (WORK / f"inputs/{tag}.properties").write_text(
            "".join(f"{key}={value}\n" for key, value in case.items()), encoding="ascii")
        coords, _ = coordinates(case, tag)
        coords.astype(">f8").tofile(WORK / f"inputs/{tag}.xyz")


def decode(data):
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", errors="replace")


def run(args):
    if not environ.get("COMSOL_BIN"):
        raise RuntimeError("Set COMSOL_BIN to the COMSOL 6.4 directory containing comsolbatch.exe and comsolcompile.exe.")
    prepare()
    name = "RealisticBiot3DComsolSuite"
    if args.compile or not (ROOT / f"{name}.class").exists():
        result = subprocess.run([BIN / "comsolcompile.exe", ROOT / f"{name}.java"], capture_output=True)
        message = decode(result.stdout + result.stderr)
        (WORK / "logs/compile.log").write_text(message, encoding="utf-8")
        if result.returncode or "ERROR" in message or not (ROOT / f"{name}.class").exists():
            raise RuntimeError(message)
    (WORK / "job.properties").write_text(
        f"root={ROOT.as_posix()}\ncases={','.join(args.cases)}\ntiers={','.join(args.tiers)}\n", encoding="utf-8")
    stem = "_".join(args.cases) + "-" + "_".join(args.tiers)
    progress = WORK / f"logs/{stem}.progress.log"
    stdout = WORK / f"logs/{stem}.stdout.log"
    cmd = [BIN / "comsolbatch.exe", "-inputfile", ROOT / f"{name}.class", "-prefsdir",
           WORK / "prefs", "-tmpdir", WORK / "tmp", "-np", "8", "-nosave", "-batchlog", progress]
    with stdout.open("wb") as stream:
        result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    output = decode(stdout.read_bytes())
    # The batch launcher can return zero after a Model Method exception.
    if result.returncode or "SUITE_COMPLETE" not in output:
        raise RuntimeError(f"COMSOL did not finish. See {stdout} and {progress}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=TAGS, default=TAGS)
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=TIERS)
    run(parser.parse_args())
