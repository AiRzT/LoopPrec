"""Additional validation for heat_bench.py; run after producing all six base cases."""

from heat_bench import (
    OUT,
    Frozen,
    H,
    assemble,
    csv,
    don_element,
    getnet,
    interp,
    json,
    noem_solve,
    now,
    np,
    rel,
    sp,
)


def load_case(case):
    with np.load(OUT / (case + "_fields.npz")) as data:
        d = dict(data)
    with np.load(OUT / (case + "_grid.npz")) as data:
        grid = dict(data)
    z = d["outer_nodes"]
    w = z[:, 0].max()
    left = np.flatnonzero(np.abs(z[:, 0]) < 1e-9)
    right = np.flatnonzero(np.abs(z[:, 0] - w) < 1e-9)
    j = np.r_[left[np.argsort(-z[left, 1])], right[np.argsort(z[right, 1])]]
    np.testing.assert_allclose(z[j], d["xy"][d["fixed"]], atol=1e-8)
    P = sp.load_npz(OUT / (case + "_P.npz"))
    return d, grid, j, P


def sweep(n, model):
    case = f"heat_{n * n}"
    d, grid, j, P = load_case(case)
    z = d["outer_nodes"]
    h = d["interface"]
    F = assemble(d["xy"], d["tri"])
    Fbc = -F[d["free"]][:, d["fixed"]]
    A = sp.load_npz(OUT / (case + "_A.npz"))
    del F
    t = now()
    lu = sp.linalg.splu(A.tocsc(), permc_spec="COLAMD")
    fac_time = now() - t
    G = assemble(z, d["outer_triangles"])
    points, mask = grid["points"], grid["mask"]
    W = interp(z, points[~mask])
    with np.load(H / "multi_hole_problem" / "bc_set" / f"HoleNum_{n}BCs.npz") as archive:
        values = np.hstack([archive[s + "_T_BC_list"] for s in ("left", "right")])
    assert values.shape == (20, j.size)
    rows = []
    v = np.empty(len(d["xy"]))
    for sample, bc in enumerate(values):
        v[d["fixed"]] = bc
        b = Fbc @ bc
        t = now()
        ref = lu.solve(b)
        t1 = now()
        v[d["free"]] = ref
        rg = P @ v
        residual = np.linalg.norm(b - A @ ref) / np.linalg.norm(b)
        assert residual < 1e-9
        t2 = now()
        u, count, update, eq = noem_solve(model, G, z, bc, j, h)
        t3 = now()
        gm, ng = model.decode(z, u[h], d["centres"], points)
        ng[~gm] = W @ u
        t4 = now()
        assert np.array_equal(gm, mask)
        if sample == 0:
            assert rel(rg, grid["reference"]) < 1e-9
            assert rel(ng, grid["noem"]) < 1e-5
        rows.append(
            {
                "case": case,
                "sample": sample,
                "holes": n * n,
                "NOEM_error_grid_pct": 100 * rel(ng, rg),
                "NOEM_error_grid_inside_pct": 100 * rel(ng[gm], rg[gm]),
                "NOEM_error_grid_outside_pct": 100 * rel(ng[~gm], rg[~gm]),
                "NOEM_Newton_s": t3 - t2,
                "NOEM_decode_grid_s": t4 - t3,
                "NOEM_iterations": count,
                "last_relative_update": update,
                "free_interface_residual_abs": eq,
                "converged": update < 0.001,
                "FEM_shared_factor_s": fac_time,
                "FEM_backsolve_s": t1 - t,
                "FEM_relative_residual": residual,
            }
        )
        if (sample + 1) % 5 == 0:
            print(case, sample + 1, "of 20", flush=True)
    errors = np.array([r["NOEM_error_grid_pct"] for r in rows])
    summary = {
        "holes": n * n,
        "count": len(rows),
        "converged": sum(r["converged"] for r in rows),
        "mean_pct": errors.mean(),
        "population_std_pct": errors.std(),
        "sample_std_pct": errors.std(ddof=1),
        "median_pct": np.median(errors),
        "min_pct": errors.min(),
        "max_pct": errors.max(),
        "worst_sample": int(errors.argmax()),
        "FEM_shared_factor_s": fac_time,
        "FEM_mean_backsolve_s": np.mean([r["FEM_backsolve_s"] for r in rows]),
        "NOEM_mean_Newton_s": np.mean([r["NOEM_Newton_s"] for r in rows]),
    }
    print(summary, flush=True)
    return rows, summary


def run_sweep():
    model = Frozen(getnet())
    records, summary = [], []
    for n in (1, 2, 4, 10):
        rows, stats = sweep(n, model)
        records.extend(rows)
        summary.append(stats)
        with (OUT / "heat_20samples.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        (OUT / "heat_20samples.json").write_text(json.dumps(summary, indent=2))


def fig4_check():
    # Use the original single-hole mesh, penalty BCs, solver and interior sampler.
    from heat_transfer.fem_solver import don_solver, fem_solver, meshing
    from heat_transfer.single_hole_problem import get_don_mesh, visualization

    from heat_bench import boundary

    net = getnet()
    xy, tri, outer = meshing.get_mesh(0.1, 1.6, 1.6, 0.15, 0.01)
    z, tz, border, h = get_don_mesh.generate_mesh(0.1, 1.6, 1.6, 0.8, 0.8, 0.8, 0.8, 0.05)
    fixed = boundary(xy, outer, 1.6)
    j = boundary(z, border, 1.6)
    rows = []
    for case in ("fig4_bc1", "fig4_bc2"):
        d, grid, _, _ = load_case(case)
        bc = d["bc"]
        ref = fem_solver.solver(xy, tri, bc, fixed, [], [], 1, "tri3")
        u = don_solver.one_solver(z, tz, bc, j, [], [], h, don_element, 1, "tri3")
        p, v = visualization.get_don_domain_results(
            net, 0.8, 0.8, u[h], 0.15, don_visual_node_num=100, x0=0.4, y0=0.4, is_zeromean=True
        )
        rg = interp(xy, grid["points"]) @ ref
        ng = interp(np.vstack([z, p]), grid["points"]) @ np.r_[u, v.ravel()]
        rec = {
            "case": case,
            "FEM_nodes": len(xy),
            "NOEM_nodes": len(z),
            "original_error_grid_pct": 100 * rel(ng, rg),
            "adapted_error_grid_pct": 100 * rel(grid["noem"], grid["reference"]),
            "FEM_field_gap_pct": 100 * rel(grid["reference"], rg),
            "NOEM_field_gap_pct": 100 * rel(grid["noem"], ng),
        }
        print(rec, flush=True)
        rows.append(rec)
    (OUT / "heat_fig4_check.json").write_text(json.dumps(rows, indent=2))


def multi_decode_check():
    """Change postprocessing alone. Keep all NOEM interface values and the FEM fixed."""
    from heat_transfer.multi_hole_problem import visualization

    net = getnet()
    rows = []
    for n in (1, 2, 4, 10):
        case = f"heat_{n * n}"
        d, grid, _, _ = load_case(case)
        z = d["outer_nodes"]
        u = d["outer_T"]
        # scalability_test.run rebuilds the concatenation from don_node on each pass.
        # Thus the arrays passed to griddata retain only the last NOE interior.
        h = d["interface"][-1]
        x0, y0 = d["centres"][-1] - 0.4
        p, v = visualization.get_don_domain_results(
            net, 0.8, 0.8, u[h], 0.15, don_visual_node_num=100, x0=x0, y0=y0, is_zeromean=True
        )
        ng = interp(np.vstack([z, p]), grid["points"]) @ np.r_[u, v.ravel()]
        rec = {
            "case": case,
            "sample": 0,
            "holes": n * n,
            "last_only_interpolated_error_pct": 100 * rel(ng, grid["reference"]),
            "all_direct_error_pct": 100 * rel(grid["noem"], grid["reference"]),
        }
        rows.append(rec)
        print(rec, flush=True)
    (OUT / "heat_decode_check.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    fig4_check()
    multi_decode_check()
    run_sweep()
