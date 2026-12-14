"""Recalculate the paper's comparison tables from archived rows, on the CPU."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent


def records(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def heat_cost():
    base = ROOT / "ncs_paper_compare/noem/heat_outputs"
    info = json.loads((base / "heat_info.json").read_text())
    trial, = [r for r in records(base / "heat_summary.csv") if r["case"] == "heat_100"]
    assert (int(trial["FEM_free"]), int(trial["NOEM_free"])) == (541053, 73606)
    fem = sum(float(trial[k]) for k in ("FEM_mesh_s", "FEM_assemble_s", "FEM_solve_s"))
    noem = info["model_read_s"] + info["shared_gram_setup_s"] + sum(
        float(trial[k]) for k in ("NOEM_mesh_s", "NOEM_assemble_s", "NOEM_Newton_s", "NOEM_decode_to_free_s"))
    print(f"100 holes, new geometry (s)   FEM {fem:.2f}   NOEM {noem:.2f}")
    rows = records("noem_replay/loop/batch/heat_100.csv")
    for method in ("lu", "jacobi", "loop", "loop_lbr"):
        tests = [r for r in rows if r["method"] == method]
        assert len(tests) == 20 and all(r["passed"] == "1" for r in tests)
        total = float(tests[0]["setup_s"]) + sum(float(r["online_s"]) for r in tests)
        print(f"20 boundary samples (s)   {method:10} {total:.2f}")


def scalar_fields():
    mesh = {r["case"]: float(r["field_change_pct"]) for r in records("noem_replay/results/comsol_last.csv")}
    rows = records("noem_replay/results/vs_comsol.csv")
    print("Field errors (%)       mesh     public  retrained  LoopPrec    full LU")
    for case in ("fig4b", "fig4c", "fig5b", "heat_100", "flow_b", "flow_e"):
        d = {r["method"]: float(r["rel_pct"]) for r in rows if r["case"] == case and r["solver_pass"] == "1"}
        refit = "NOEM_weights" if case.startswith("flow_") else "NOEM_HC_new"
        vals = [d[k] for k in ("NOEM_public", refit, "loop_lbr", "lu")]
        print(f"{case:15} {mesh[case]:11.6f}" + "".join(f" {x:9.5f}" for x in vals))


def transfer():
    print("Biot systems       converged  <=1s   <=1s repeat")
    trials = [records(f"biot_retrain/records/{tag}.csv") for tag in ("main", "repeat")]
    for method in ("bottom", "slow", "schur", "fixed_schur", "bottom_j12", "gmg"):
        counts = []
        for rows in trials:
            selected = [r for r in rows if r["method"] == method and float(r["tau"]) == 1e-8]
            assert len(selected) == len({(r["ix"], r["mode"]) for r in selected}) == 36
            solved = [r for r in selected if max(float(r["cpu_u"]), float(r["cpu_q"])) <= 1e-8]
            counts.append((len(solved), sum(float(r["total_s"]) <= 1 for r in solved)))
        print(f"{method:18} {counts[0][0]:8} {counts[0][1]:5} {counts[1][1]:12}")


def timing():
    for grid, base in ((1, "hybrid_loop"), (2, "mg_loop")):
        ratios = []
        for seed in range(2026121200, 2026121224):
            rows = records(f"hints_comparison/matched/s{grid}_{seed}.csv")
            def elapsed(tag):
                hits = [float(r["total_s"]) for r in rows if r["tag"] == tag and r["checked"] == "True"]
                assert len(hits) == (3 if grid == 1 else 1)
                return median(hits)
            ratios.append(elapsed("lower_don") / elapsed(base))
        print(f"Grid {grid}   median paired DeepONet / LoopPrec time ratio {median(ratios):.2f}")


if __name__ == "__main__":
    scalar_fields()
    heat_cost()
    transfer()
    timing()
