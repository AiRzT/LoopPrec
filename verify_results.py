"""Check the headline figures against the saved runs. Uses only the standard library."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timing():
    with (ROOT / "ncs_dual/results/comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["gpus"] == "2" and r["environment"] == "host"]
    totals = {}
    for row in rows:
        name = row["method"]
        require(name not in totals, f"Ambiguous timing for {name}")
        require(int(row["free_complex"]) == 103050746, "Unexpected system size")
        target = float(row["target"])
        require(target == 1e-8 and all(0 <= float(row[k]) <= target for k in ("cpu_u", "cpu_q")),
                f"Block tolerance failed for {name}")
        total = sum(float(row[k]) for k in ("grid_s", "setup_s", "solve_s"))
        require(math.isclose(total, float(row["total_stages_s"]), rel_tol=1e-10), name)
        totals[name] = total
        print(f"{name} on two GPUs  {total:.2f} s  ({row['steps']} iterations)")
    reduction = 100 * (1 - totals["Looped-LBR"] / totals["Schur-SA-AMG-mf"])
    require(round(reduction, 1) == 48.5, "Unexpected total time reduction")
    print(f"Grid + setup + solve time reduction  {reduction:.1f}%")


def accuracy():
    h8 = read_json("fem_100m/verified/comparison.json")
    native = read_json("comsol_id_native/comparison.json")
    require(h8["lbr_sha256"] == native["lbr_sha256"], "Different MPM solution hashes")
    require(h8["lbr_dof"] == native["lbr_dof"] == 103050746, "Unexpected MPM dimensions")
    require(h8["fem_fields"]["fem5"]["nodes"] == 26530624, "Unexpected H8 mesh")
    volume = h8["lumped_nodal_percent"]["lbr_vs_fem5"]["soil"]
    u, p = volume["displacement"], volume["pressure"]
    require((round(u, 4), round(p, 4)) == (0.3483, 0.8217), "Unexpected volume comparison")
    print(f"Volume-weighted differences vs fine H8  displacement {u:.4f}%  pressure {p:.4f}%")
    require(native["tiers"]["p2f"]["dof"] == 412864, "Unexpected COMSOL mesh")

    def force(method):
        ring = native["forces_N"][method]["ring"]
        return [complex(ring[c]["real"], ring[c]["imag"]) for c in ("Fx", "Fz")]

    pred, ref = force("lbr"), force("p2f")
    error = 100 * math.sqrt(sum(abs(x-y)**2 for x, y in zip(pred, ref)) / sum(abs(y)**2 for y in ref))
    require(math.isclose(error, native["lbr_vs_comsol_pct"]["p2f"]["pressure_force_xz"], rel_tol=1e-10)
            and round(error, 4) == 5.2431, "Unexpected complex pipe force difference")
    print(f"Complex pipe force difference vs fine COMSOL P2/P2  {error:.4f}%")


if __name__ == "__main__":
    timing()
    accuracy()
