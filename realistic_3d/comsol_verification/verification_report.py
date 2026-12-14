"""Write the engineering report from measured solver and postprocessing quantities."""
import numpy as np

from run_suite import CASES, ROOT, TAGS, TIERS


def write_report(doc, fields):
    cases = doc["cases"]
    short = dict(sun="Sun Test 10", id="Trench-ID", ood="HardOOD", time="Sumer-Time")
    stats = [item for case in cases.values() for item in case["tiers"].values()]
    checks = [item["boundary_checks"] for item in stats]
    darcy = [s["darcy_checks"] for s in stats]
    keys = ("q", "displacement", "qw", "F")
    sun = cases[CASES["sun"]["case_id"]]["tiers"]
    tr = fields["time","fine"]
    peak = np.argmax(tr["F"][:,1])
    min_g = min(tr["min_g"])
    measured = np.asarray(doc["experiment"]["measured"])
    predicted = np.array(sun["fine"]["predicted_sensor_amplitudes"])
    worst = np.argmax(abs(predicted - measured))
    maximum_q = max(case["relative_l2"]["medium_to_fine"]["q"] for case in cases.values())
    maximum_w = max(case["relative_l2"]["medium_to_fine"]["qw"] for case in cases.values())
    report = [f"""# Independent 3D COMSOL verification of wave–seabed–pipe interaction

COMSOL Multiphysics 6.4.0.293 completed four matched cases on three tetrahedral meshes in one {doc['batch_elapsed_s']} s batch using eight processor threads. Across the four cases, medium-to-fine changes reached {100*maximum_q:.2f}% in the volume pressure and {100*maximum_w:.2f}% on the pipe wall. The fine Sun model differed from the eight digitized Test 10 measurements by {100*sun['fine']['sensor_relative_l2']:.2f}% in relative L₂ amplitude. The largest sensor residual occurred near {doc['experiment']['angles_deg'][worst]:.2f}°, where COMSOL gave {predicted[worst]:.4f} and the measured value was {measured[worst]:.4f}.

## Meshes and solution cost

Each cell gives **tetrahedra / solved DOFs / solve time in seconds**. Solved DOFs come from the batch solver. The raw timing rows give the stored solution-vector length, which also includes internal DOFs. Solve times cover study generation, assembly and solution. The batch time also includes start-up, geometry, meshing and evaluation.

| Case | Coarse | Medium | Fine |
|---|---:|---:|---:|"""]
    for tag in TAGS:
        levels = cases[CASES[tag]["case_id"]]["tiers"]
        text=[f"{s['tetrahedra']:,} / {s['dofs']:,} / {s['solve_s']:.1f}" for s in levels.values()]
        report.append("| "+" | ".join([short[tag]]+text)+" |")
    report.append(f"""
The maximum sizes in the bulk, on the pipe and at the mudline were respectively (0.220, 0.043, 0.103) m on coarse, (0.155, 0.030, 0.073) m on medium and (0.110, 0.021, 0.052) m on fine. The lowest reported element quality was {min(s["min_element_quality"] for s in stats):.3f}. Displacement used linear Lagrange functions, pressure quadratic Lagrange functions, and the local transient state one discontinuous constant per tetrahedron.

## Refinement and GCI

Each table entry gives **coarse→medium / medium→fine** relative L₂ change in percent. The denominator is the finer result. Norms use all soil sampling nodes with equal weight, all wall sections and angles for wall pressure, both components for pressure force, and all three components for displacement. Harmonic comparisons retain complex phase. Transient comparisons concatenate all saved times. The volume norm therefore represents the supplied nonuniform sampling grid.

| Case | Volume q (%) | Displacement (%) | Wall q (%) | Pressure force (%) |
|---|---:|---:|---:|---:|""")
    for tag in TAGS:
        rec=cases[CASES[tag]["case_id"]]["relative_l2"]
        vals=[f"{100*rec['coarse_to_medium'][k]:.2f} / {100*rec['medium_to_fine'][k]:.2f}" for k in keys]
        report.append("| "+" | ".join([short[tag]]+vals)+" |")
    report.append("""
**Fine-grid GCI with an assumed first-order rate (%)** uses 1.25 times the medium-to-fine relative change divided by (r−1), with r = (N_fine/N_medium)^(1/3). These values quantify sensitivity to a stated rate assumption. The JSON also gives both refinement ratios, both nominal GCIs, increment alignment and an apparent-order GCI wherever the difference norms admit a positive power-law fit and the increments have a positive inner product. Changing directions between meshes weakens that fit. The three meshes do not establish an asymptotic error bound for every output. [GCI formulation, Celik et al.](https://doi.org/10.1115/1.2960953)

| Case | Volume q | Displacement | Wall q | Pressure force |
|---|---:|---:|---:|---:|""")
    for tag in TAGS:
        index=cases[CASES[tag]["case_id"]]["gci"]
        report.append("| "+" | ".join([short[tag]]+[f"{100*index[k]['nominal_fine']:.2f}" for k in keys])+" |")
    report.append(f"""
## Sun Test 10 flume comparison

The reference amplitudes below come directly from the supplied digitized sensor CSV. COMSOL evaluated each sensor separately at y = 0 and r = R + 0.1 mm, using the full-precision angle in the evaluation grid. Its angle and amplitude copies agree with the CSV to its printed precision. The calculation used the manifest values T = 1.4 s, wave height 0.14 m, water depth 0.40 m and P₀ = 428.06245 Pa. The sensor amplitudes entered only the comparison. No experimental uncertainty was supplied, so the error measures agreement with the digitized points. [Sun et al., original wave-flume study](https://doi.org/10.1016/j.oceaneng.2019.01.022)

| Sensor | Angle (°) | Measured | Coarse | Medium | Fine | Fine − measured |
|---|---:|---:|---:|---:|---:|---:|""")
    for i,(deg,amp) in enumerate(zip(doc["experiment"]["angles_deg"], measured)):
        preds=[sun[t]["predicted_sensor_amplitudes"][i] for t in TIERS]
        report.append(f"| S{i+1} | {deg:.3f} | {amp:.5f} | "+" | ".join(f"{p:.5f}" for p in preds)+f" | {preds[-1]-amp:+.5f} |")
    report.append("| **Relative L₂ error** | | | "+" | ".join(f"**{100*sun[t]['sensor_relative_l2']:.2f}%**" for t in TIERS)+" | |")
    report.append(f"""
## Assembly and boundary verification

The 3.20 × 1.20 × 0.58 m soil block contains a cylindrical void of radius 0.05 m along y. Each model imports its supplied log₁₀ conductivity grid, interpolates it linearly in metres, holds the nearest edge value beyond each axis and exponentiates the result. The harmonic load is P₀ exp[−i(kₓx+kᵧy)] for the exp(+iωt) convention. The stationary study solves quasistatic solid mechanics with the native Biot pressure coupling active, Darcy storage in frequency form and the explicit mass source −ρw iω αB div(u). The transient study uses the native time-dependent Biot coupling and the specified ramped sinusoid.

| Boundary | Solid mechanics | Darcy flow |
|---|---|---|
| Bottom and four pipe faces | All translations fixed | Natural zero normal flux |
| Four lateral walls | Roller, normal translation fixed and tangential translations free | Natural zero normal flux |
| Mudline | Total traction (0, 0, −p_mud) | Prescribed excess pressure p_mud |

Every geometric face was assigned once in the boundary classification. The log records face IDs, the active coupling assertion and the maximum displacement on the actual pipe surface. Over all tiers and times this pipe maximum was {max(s['pipe_trace_max_m'] for s in stats):.2e} m. On the supplied grid the largest constrained bottom or lateral displacement component was {max(max(b[k] for k in ('bottom_abs_m','x_roller_normal_abs_m','y_roller_normal_abs_m')) for b in checks):.2e} m. The largest absolute mudline pressure discrepancy at sampled points was {max(b['mudline_max_abs_q_error'] for b in checks):.2e} P₀. Natural flux and applied traction were checked by feature assignment. [COMSOL Biot coupling](https://doc.comsol.com/6.4/doc/com.comsol.help.models.ssf.biot_poroelasticity/biot_poroelasticity.html)

Native Equation View assigns `dl.g = gamma_w/rho_w` for conductivity conversion with gravity loading disabled. In the transient study the coupling supplies the operative storage, so `poro.Sp = storage` enforces 2.0 × 10⁻⁷ Pa⁻¹ while retaining the native volumetric-strain-rate term. At the solved states, the maximum domain-integrated relative absolute discrepancy was {max(s['mobility_relative_l1_error'] for s in darcy):.2e} for Darcy mobility κ/μ against Kfield/γw and {max(s['storage_relative_l1_error'] for s in darcy):.2e} for storage. A separate weak mass check integrated the specified pressure, volumetric-strain and generation terms with the test function 1−z/Hs and added the Darcy diffusion term. Dividing the peak absolute residual by the peak integrated sum of absolute storage/source and flux contributions gave a maximum of {max(s['darcy_checks']['normalized_weak_mass_residual'] for tag in TAGS[:3] for s in cases[CASES[tag]['case_id']]['tiers'].values()):.2e} for harmonic solves and {max(s['darcy_checks']['normalized_weak_mass_residual'] for s in cases[CASES['time']['case_id']]['tiers'].values()):.2e} at transient output times. This tests one admissible spatial balance independently of the solver convergence message.

## Transient softening and pipe uplift

The model solved from 0 to {tr['time'][-1]:.6f} s with adaptive internal steps, relative tolerance 10⁻³ and 25 output times spanning three periods. At each element the stress ratio uses τ_eq = von Mises stress/√3 and σ′v0 = max[9500(Hs−z), 250] Pa with lengths in metres. The same explicit rᵤ evolution expression drives both the domain ODE and the capped Darcy generation source. The fine-mesh domain minimum of G_eff/G₀ fell from 1 to {min_g:.5f}, equivalent to {min_g*CASES['time']['G0_pa']/1e6:.4f} MPa. The peak positive pressure uplift among the output frames was {tr['F'][peak,1]:.4f} N at t/T = {tr['time'][peak]/CASES['time']['period_s']:.3f}. The Sumer case tests the prescribed cyclic-softening model. Experimental comparison in this suite covers Sun Test 10.

## Array and force conventions

COMSOL's native numerical `Interp` evaluated FE fields at the supplied coordinates. Volume arrays use (z, y, x) and contain exact zeros inside the analytic pipe. Outside the pipe q = p/P₀ and the stored displacement is (G₀/P₀) times the SI displacement, in metres. Wall arrays use (section, angle). Angles start at the upstream face and increase towards the crown. Field histories include t = 0. The 24-entry wall, force and deflection histories start at T/8. [COMSOL Interp API](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_results.52.082.html)

The pressure force on the pipe in newtons integrates pR(cos θ, −sin θ) over angle and section. The quadrature uses 64 periodic angular samples and trapezoidal integration over the nine sections from −0.504 to +0.504 m. Pressure is sampled 0.1 mm outside the pipe and integrated with its physical radius. Positive Fz denotes uplift. The `fp_star` and `fz_star_hist` companions divide force by P₀Dℓ, with ℓ = 1.008 m. For the requested `dz_hist`, the adopted spring convention is δz/D = Fz*/8. The file stores δz in metres and also gives δz/D. This derived deflection is a load diagnostic. The FE pipe boundary has zero displacement. The `min_g` scalars are minimum G_eff/G₀ over the entire soil domain and all saved times.

![Mesh refinement, measured pipe-wall pressure and transient uplift](comsol_mesh_sensitivity.png)

## Reproduction and files

The model inputs were restricted to the specification, manifest, four conductivity grids and evaluation coordinates in this directory. The sensor CSV supplied the experimental reference. The MPM solver and its results directory were excluded throughout. Input hashes are in the sensitivity JSON.

Run these commands from this directory in PowerShell. The first invokes the installed 6.4 compiler and batch solver. The second builds the results, sensitivity data, figure and report from the native solution samples. The uncombined production progress and stdout streams are in `work/logs/`. Development diagnostics are under `work/logs/development/`.

```powershell
python run_suite.py --compile
python postprocess.py
```

[Java model](RealisticBiot3DComsolSuite.java) · [Compiled class](RealisticBiot3DComsolSuite.class) · [Batch evidence](comsol_run.log) · [Structured sensitivity data](comsol_mesh_sensitivity.json) · [Common-grid arrays](comsol_results.npz) · [Digitized measurements](sun2019_test10_sensors.csv)
""")
    (ROOT/"COMSOL_REPORT.md").write_text("\n".join(report),encoding="utf-8")
