"""Reduce native COMSOL point evaluations. All field solves are in the Java model."""
import hashlib
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from run_suite import CASES, ROOT, TAGS, TIERS, WORK, coordinates, decode


GRID = dict(np.load(ROOT / "eval_grid.npz"))
SENSORS = np.genfromtxt(ROOT / "sun2019_test10_sensors.csv", delimiter=",", names=True, encoding="utf8", dtype=None)
METRICS = ("q", "displacement", "qw", "F")
LABELS = ("Sun", "Trench-ID", "HardOOD", "Sumer-Time")


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def read_logs():
    name = "_".join(TAGS) + "-" + "_".join(TIERS)
    raw = (WORK / f"logs/{name}.progress.log").read_bytes()
    msgs = (WORK / f"logs/{name}.stdout.log").read_bytes()
    progress, console = decode(raw), decode(msgs)
    assert "6.4.0.293" in progress and "SUITE_COMPLETE" in console
    assert not re.search(r"/\*+错误|/\*+Error", progress, re.I)
    (ROOT / "comsol_run.log").write_bytes(raw + b"\n\n----- Java model stdout -----\n" + msgs)
    counts = re.findall(r"(?:求解的自由度数[：:]|Number of degrees of freedom solved for:\s*)(\d+)", progress)
    qualities = re.findall(r"(?:最小单元质量[：:]|Minimum element quality:\s*)([.\dEe+-]+)", progress)
    rows = re.findall(r"^TIMING_ROW (\w+) (\w+) (\d+) (\d+) ([.\d]+) ([.\d]+) ([.\d]+)", console, re.M)
    assert len(rows) == len(counts) == len(qualities) == 12
    fixed = {(tag, tier):float(value) for tag, tier, value in
             re.findall(r"PIPE_TRACE_MAX_M (\w+) (\w+) (\S+)", console)}
    balances = {}
    for tag,tier,grav,mobility,storage,balance in re.findall(
            r"DARCY_CHECK (\w+) (\w+) (\S+) (\S+) (\S+) (\S+)", console):
        balances[tag,tier] = dict(gravity_conversion_m_s2=float(grav),
                                  mobility_relative_l1_error=float(mobility),
                                  storage_relative_l1_error=float(storage),
                                  normalized_weak_mass_residual=float(balance))
    elapsed = re.findall(r"(?:总时间[：:]\s*(\d+)\s*s|Total time:\s*(\d+)\s*s)", progress)
    res = {}
    for row, dof, quality in zip(rows, counts, qualities, strict=True):
        tag, tier, ne, nstored, mesh, solve, sample = row
        assert 0 < int(dof) <= int(nstored) and float(quality) > 0
        assert f"ACTIVE_COUPLING {tag} {tier} true" in console
        # Harmonic states are solved directly. Interpolated transient output
        # states also contain the time integrator's derivative error.
        check = balances[tag,tier]
        assert check["normalized_weak_mass_residual"] < (5e-3 if tag == "time" else 1e-8), check
        res[tag, tier] = dict(tetrahedra=int(ne), dofs=int(dof), stored_solution_size=int(nstored),
                              min_element_quality=float(quality), mesh_s=float(mesh), solve_s=float(solve),
                              evaluate_and_export_s=float(sample), pipe_trace_max_m=fixed[tag,tier],
                              darcy_checks=check)
    return res, int(next(a or b for a, b in elapsed))


def pressure_force(qw, case):
    """Pressure on the pipe, SI newtons. Final axes on input are (section, angle)."""
    theta = np.deg2rad(GRID["theta_wall_deg"])
    np.testing.assert_allclose(np.diff(np.r_[theta, 2*np.pi]), 2*np.pi / theta.size)
    np.testing.assert_allclose(GRID["y_sec"][[0, -1]], np.array([-0.42, 0.42]) * case["ly"])
    weights = np.stack((np.cos(theta), -np.sin(theta)), axis=-1)
    line_load = (qw @ weights) * (case["p0_pa"] * case["pipe_radius"] * 2*np.pi / theta.size)
    return np.trapezoid(line_load, GRID["y_sec"], axis=-2)


def read_fields(tag, tier):
    case = CASES[tag]
    pts, mask = coordinates(case, tag)
    nt = 25 if tag == "time" else 1
    dtype = ">f8" if tag == "time" else ">c16"
    native = np.fromfile(WORK / f"raw/{tag}_{tier}.bin", dtype=dtype)
    data = native.astype(float if tag == "time" else complex).reshape(4, nt, len(pts))
    assert np.isfinite(data).all()
    n = mask.sum()
    vol = np.zeros((4, nt, *mask.shape), dtype=data.dtype)
    vol[:, :, mask] = data[:, :, :n]
    assert np.count_nonzero(vol[:, :, ~mask]) == 0
    qw = data[3, :, n:n+576].reshape(nt, 9, 64)
    force = pressure_force(qw, case)
    result = dict(q=vol[3], displacement=vol[:3], qw=qw, F=force)
    if tag == "sun":
        result["sensors"] = abs(data[3, 0, -8:])
    if tag == "time":
        hist = np.loadtxt(WORK / f"raw/{tag}_{tier}_history.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(hist[:, 0], np.arange(25)*case["period_s"]/8, rtol=1e-13, atol=1e-14)
        assert 1 - case["softening_alpha"]*case["max_damage_ru"] <= min(hist[:, 1]) < 1
        assert hist[0, 1] == 1 and np.max(np.diff(hist[:, 1])) < 1e-8
        assert np.max(abs(data[:, 0])) < 1e-8
        result.update(time=hist[:, 0], min_g=hist[:, 1])
    else:
        assert np.linalg.norm(data.imag) > 0
    return result


def boundary_checks(tag, a):
    case = CASES[tag]
    ph = case["kx"]*GRID["x_nodes"][None, :] + case["ky"]*GRID["y_nodes"][:, None]
    if tag == "time":
        wt = 2*np.pi*a["time"][:, None, None]/case["period_s"]
        ramp = (1 - np.cos(np.pi*np.minimum(1, a["time"]/case["period_s"]))) / 2
        wave = ramp[:, None, None] * np.sin(wt-ph)
    else:
        wave = np.exp(-1j*ph)
    disp = a["displacement"] * (case["p0_pa"]/case["G0_pa"])
    checks = dict(bottom_abs_m=float(abs(disp[:, :, 0]).max()),
                  x_roller_normal_abs_m=float(abs(disp[0, :, :, :, [0,-1]]).max()),
                  y_roller_normal_abs_m=float(abs(disp[1, :, :, [0,-1], :]).max()),
                  mudline_max_abs_q_error=float(abs(a["q"][:, -1]-wave).max()))
    assert max(checks[k] for k in checks if k.endswith("_m")) < 1e-11
    assert checks["mudline_max_abs_q_error"] < 0.01, checks
    return checks


def gci(arrays, counts):
    """Fit a single leading power to difference norms for unequal h ratios."""
    c, m, f = arrays
    dc, df = c-m, m-f
    rcm, rmf = (counts[1]/counts[0])**(1/3), (counts[2]/counts[1])**(1/3)
    assert min(rcm, rmf) > 1
    nc, nf = np.linalg.norm(dc), np.linalg.norm(df)
    direction = float(np.vdot(dc.ravel(), df.ravel()).real / (nc*nf))
    ratio = nc/nf
    def residual(p):
        return rmf**p * np.expm1(p*np.log(rcm)) / np.expm1(p*np.log(rmf)) - ratio
    p = None
    if direction > 0 and residual(1e-6) < 0 < residual(100):
        p = brentq(residual, 1e-6, 100)
    em, ef = relative(c, m), relative(m, f)
    return dict(r_cm=rcm, r_mf=rmf, difference_alignment=direction, apparent_norm_order=p,
                observed_medium=None if p is None else 1.25*em/(rcm**p-1),
                observed_fine=None if p is None else 1.25*ef/(rmf**p-1),
                assumed_order=1, nominal_medium=1.25*em/(rcm-1), nominal_fine=1.25*ef/(rmf-1))


def store_results(a, tag, tier, out):
    pre = f"{tag}_{tier}_"
    case = CASES[tag]
    scale = case["p0_pa"] * 2*case["pipe_radius"] * np.ptp(GRID["y_sec"])
    if tag == "time":
        out[pre+"q_hist"] = a["q"]
        out[pre+"fz_hist"] = a["F"][1:, 1]
        out[pre+"min_g"] = np.float64(min(a["min_g"]))
        if tier == "fine":
            for k, u in zip(("u","v","w"), a["displacement"]):
                out[pre+k+"_hist"] = u
            out[pre+"qw_hist"] = a["qw"][1:]
            out[pre+"fz_star_hist"] = a["F"][1:, 1]/scale
            out[pre+"dz_over_D_hist"] = out[pre+"fz_star_hist"]/case["pipe_spring_k_star"]
            out[pre+"dz_hist"] = 2*case["pipe_radius"]*out[pre+"dz_over_D_hist"]
            out["time_s"] = a["time"]
    else:
        out[pre+"q"] = a["q"][0]
        out[pre+"qw"] = a["qw"][0]
        if tier == "fine":
            for k, u in zip(("u","v","w"), a["displacement"]):
                out[pre+k] = u[0]
            out[pre+"fp"] = a["F"][0]
            out[pre+"fp_star"] = a["F"][0]/scale
        if tag == "sun":
            out[pre+"sensors"] = a["sensors"]


def plot(all_fields, summary):
    colors = ("#825B16", "#287F85", "#253859")
    styles = (":", "--", "-")
    theta = GRID["theta_wall_deg"]
    th_closed = np.r_[theta, 360.]
    def closed(a):
        return np.r_[a, a[0]]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"legend.frameon":False,"axes.titlelocation":"left"})
    fig, ((a,b),(c,d)) = plt.subplots(2,2,figsize=(10.4,7.2),layout="constrained")
    for i,tier in enumerate(TIERS):
        # Draw the coarse line last where curves overlap, using dashes to expose the other tiers.
        a.plot(th_closed, closed(abs(all_fields["sun",tier]["qw"][0,4])), styles[i],
               color=colors[i], lw=1.6, label=tier.title(), zorder=4-i)
    a.scatter(SENSORS["angle_deg"], SENSORS["measured_abs_p_over_P0"], marker="o",
              color="white",edgecolor="black",s=30,zorder=6,label="Flume sensors")
    a.set(title="A   Sun Test 10", ylabel=r"Wall pressure amplitude, $|p|/P_0$")
    a.legend(ncol=2,fontsize=8,loc="upper right")
    xpos=np.arange(4)
    for i, (pair, metric, color, hatch, label) in enumerate([
        ("coarse_to_medium","q","#7193B1","","Volume C–M"),
        ("medium_to_fine","q","#244966","","Volume M–F"),
        ("coarse_to_medium","qw","#E9B887","///","Wall C–M"),
        ("medium_to_fine","qw","#A64B24","///","Wall M–F")]):
        vals=[100*summary[CASES[tag]["case_id"]]["relative_l2"][pair][metric] for tag in TAGS]
        b.bar(xpos+(i-1.5)*0.19,vals,width=0.18,color=color,edgecolor="#363636",lw=.5,hatch=hatch,label=label)
    b.axhline(2,color="#626262",linestyle=":",lw=1)
    b.text(.99,2.03,"2% target",ha="right",va="bottom",fontsize=7.5,
           color="#434343",transform=b.get_yaxis_transform())
    b.set(title="B   Pressure change with refinement",ylabel=r"Relative $L_2$ change (%)",
          xticks=xpos,xticklabels=LABELS,ylim=(0,None))
    b.legend(ncol=2,fontsize=8)
    for tag,color in (("id","#247361"),("ood","#934B36")):
        for i,tier in enumerate(TIERS):
            c.plot(th_closed,closed(abs(all_fields[tag,tier]["qw"][0,4])),styles[i],
                   color=color,lw=1.5,zorder=4-i,label=f"{'ID' if tag=='id' else 'HardOOD'} {tier}")
    c.set(title="C   Oblique trench loading at midspan", ylabel=r"Wall pressure amplitude, $|p|/P_0$")
    c.legend(ncol=2,fontsize=7.5)
    for ax in (a,c):
        ax.set(xlabel=r"Pipe angle $\theta$ (deg)", xlim=(0,360),xticks=[0,90,180,270,360])
    for i,tier in enumerate(TIERS):
        results=all_fields["time",tier]
        d.plot(results["time"]/CASES["time"]["period_s"],results["F"][:,1],styles[i],
               color=colors[i],lw=1.6,zorder=4-i,label=tier.title())
    d.axhline(0,color="#777777",lw=.6)
    d.set(title="D   Sumer transient pressure uplift", xlabel=r"Time, $t/T$",
          ylabel=r"Vertical pressure force $F_z$ (N)", xlim=(0,3), xticks=np.arange(0,3.1,.5))
    ymin,ymax=d.get_ylim()
    d.set_ylim(ymin,ymax+.12*(ymax-ymin))
    d.legend(ncol=3,fontsize=8,loc="upper left")
    for ax in (a,b,c,d):
        ax.grid(axis="y",alpha=.22,lw=.6); ax.set_axisbelow(True)
    fig.savefig(ROOT / "comsol_mesh_sensitivity.png",dpi=350,facecolor="white")
    plt.close(fig)


def main():
    np.testing.assert_allclose(GRID["sun_sensor_angles_deg"], SENSORS["angle_deg"],rtol=0,atol=5.1e-7)
    np.testing.assert_allclose(GRID["sun_sensor_measured"], SENSORS["measured_abs_p_over_P0"],rtol=0,atol=5.1e-9)
    # Constant pressure cancels. The first cosine/sine modes have analytical
    # resultants along +x and -z for the supplied pipe angle convention.
    theta = np.deg2rad(GRID["theta_wall_deg"])
    modes = np.stack([np.ones_like(theta), np.cos(theta), np.sin(theta)])
    rings = np.broadcast_to(modes[:,None,:], (3,9,64))
    scale = np.pi * CASES["sun"]["pipe_radius"] * np.ptp(GRID["y_sec"]) * CASES["sun"]["p0_pa"]
    np.testing.assert_allclose(pressure_force(rings, CASES["sun"])/scale,
                               [[0,0],[1,0],[0,-1]],atol=1e-14)
    stats, wall_seconds = read_logs()
    summary, out, fields = {}, {}, {}
    for tag, case in CASES.items():
        rec = dict(tiers={}, relative_l2={}, gci={})
        summary[case["case_id"]] = rec
        for tier in TIERS:
            a = fields[tag,tier] = read_fields(tag,tier)
            s = rec["tiers"][tier] = stats[tag,tier]
            s["boundary_checks"] = boundary_checks(tag,a)
            if tag == "sun":
                s["sensor_relative_l2"] = relative(a["sensors"], SENSORS["measured_abs_p_over_P0"])
                s["predicted_sensor_amplitudes"] = a["sensors"].tolist()
            if tag == "time":
                s["minimum_G_over_G0"] = float(min(a["min_g"]))
                s["peak_upward_force_N"] = float(max(a["F"][:,1]))
            store_results(a,tag,tier,out)
        for lo,hi in zip(TIERS,TIERS[1:]):
            rec["relative_l2"][f"{lo}_to_{hi}"] = {key:relative(fields[tag,lo][key],fields[tag,hi][key]) for key in METRICS}
        for key in METRICS:
            rec["gci"][key] = gci([fields[tag,tier][key] for tier in TIERS],[stats[tag,tier]["tetrahedra"] for tier in TIERS])
        rec["pressure_2pct_pass"] = all(rec["relative_l2"]["medium_to_fine"][k] < 0.02 for k in ("q","qw"))
    np.savez_compressed(ROOT / "comsol_results.npz", **out)
    with np.load(ROOT / "comsol_results.npz", allow_pickle=False) as saved:
        assert set(saved.files) == set(out)
        volume_shape = (16,12,32)
        required = {}
        for tag in ("sun","id","ood"):
            for tier in TIERS:
                required[f"{tag}_{tier}_q"] = volume_shape
                required[f"{tag}_{tier}_qw"] = (9,64)
            for key in ("u","v","w"):
                required[f"{tag}_fine_{key}"] = volume_shape
            required[f"{tag}_fine_fp"] = (2,)
        for tier in TIERS:
            required[f"sun_{tier}_sensors"] = (8,)
            required[f"time_{tier}_q_hist"] = (25,*volume_shape)
            required[f"time_{tier}_fz_hist"] = (24,)
        for key in ("u","v","w"):
            required[f"time_fine_{key}_hist"] = (25,*volume_shape)
        required.update(time_fine_qw_hist=(24,9,64),time_fine_dz_hist=(24,),
                        time_fine_min_g=(), time_medium_min_g=())
        for k,shape in required.items():
            assert saved[k].shape == shape, (k, saved[k].shape, shape)
        for k, val in out.items():
            assert saved[k].dtype == (np.complex128 if k.startswith(("sun_", "id_", "ood_")) and not k.endswith("sensors") else np.float64)
            np.testing.assert_array_equal(saved[k],val)
    inputs = ["COMSOL_SPEC.md","cases_manifest.json","eval_grid.npz","sun2019_test10_sensors.csv"] + [
        c["log10k_grid_file"] for c in CASES.values()]
    doc=dict(comsol_version="6.4.0.293",batch_elapsed_s=wall_seconds, batch_processors=8,
             timing_definition="solve_s includes study assembly and solution; mesh and export timed separately",
             norms="Unweighted sample Euclidean norms, finer denominator; complex phasors and concatenated components/frames.",
             gci_definition="Fractions. h proportional to N_tet^(-1/3), safety factor 1.25. Nominal p=1. Observed norm fit requires positive order and positive difference alignment.",
             units=dict(q="p/P0",displacement="(G0/P0)*displacement [m]",F="pressure resultant [N]",min_g="min(G_eff/G0)",dz="equivalent spring deflection [m]"),
             inputs_sha256={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in inputs},
             experiment=dict(source="sun2019_test10_sensors.csv",angles_deg=SENSORS["angle_deg"].tolist(),
                             measured=SENSORS["measured_abs_p_over_P0"].tolist()), cases=summary)
    (ROOT/"comsol_mesh_sensitivity.json").write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    plot(fields,summary)
    from verification_report import write_report
    write_report(doc,fields)
    assert all(r["pressure_2pct_pass"] for r in summary.values()), "Pressure refinement target exceeded; see JSON."
    print("PASS: 12 native solves, native samples, mesh metrics, BC traces, 8 sensors and 25 transient frames.")


if __name__ == "__main__":
    main()
