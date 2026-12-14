"""Native COMSOL versus the saved 103M Looped + LBR solution, ID trench.

Run python -B comsol_id_native/compare.py from the project root.
All fields are read from the native Java Interp exports and the original
complex128 Looped file. The supplied tier CSV is in order of refinement.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COM = ROOT / "realistic_3d/comsol_verification"
SOURCE = ROOT / "ncs_lbr/results/polished/g14_case-1_packed_lbr_r1.npy"
CASE = "Trench3D_ID_Oblique"
OLD = ("coarse", "medium", "fine")
N = 6048
RINGS = {"": (slice(N, N+576), 64, 9), "dense_": (slice(N+576, None), 512, 65)}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coordinates(c, work):
    with np.load(COM / "eval_grid.npz") as grid:
        z, y, x = np.meshgrid(*(grid[k+"_nodes"] for k in "zyx"), indexing="ij")
        valid = np.hypot(x-c["xc"], z-c["zc"]) >= c["pipe_radius"]
        require(valid.sum() == N, "Unexpected ID volume mask")
        volume = np.column_stack((x[valid], y[valid], z[valid]))
        np.testing.assert_allclose(grid["theta_wall_deg"], np.arange(64)*360/64)
        np.testing.assert_allclose(grid["y_sec"], np.linspace(-.42*c["ly"], .42*c["ly"], 9))
    xyz = np.fromfile(work/"inputs/id.xyz", ">f8").astype(float).reshape(-1, 3)
    historical = np.fromfile(COM/"work/inputs/id.xyz", ">f8").reshape(-1, 3)
    np.testing.assert_allclose(xyz[:N+576], historical, rtol=0, atol=1.e-14)
    np.testing.assert_allclose(xyz[:N], volume, rtol=0, atol=1.e-14)
    rings = {}
    radius = c["pipe_radius"]+.0001
    for name, (sub, na, ny) in RINGS.items():
        theta = 2*np.pi*np.arange(na)/na
        ys = np.linspace(-.42*c["ly"], .42*c["ly"], ny)
        expected = np.column_stack((np.tile(c["xc"]-radius*np.cos(theta), ny),
                                    np.repeat(ys, na), np.tile(c["zc"]+radius*np.sin(theta), ny)))
        np.testing.assert_allclose(xyz[sub], expected, rtol=0, atol=1.e-14)
        rings[name] = theta, ys
    return xyz, valid, rings


def sample_lbr(c, xyz):
    row = read(SOURCE.with_suffix(".json"))
    require(row["seed"] == -1 and row["scale"] == 14 and row["dof"] == 103050746,
            "Unexpected Looped case or number of unknowns")
    require(row["method"] == "lbr" and row["passed"] and row["cpu_pass"] and row["tol"] == 1e-10,
            "Expected the CPU-verified refined Looped + LBR solution")
    # GPU reductions need not reproduce the original array bit for bit.
    # Verify the current file against its own passing solve record.
    require(sha(SOURCE) == row["npy_sha256"], "Stored Looped solution hash mismatch")
    print("Matches original field bytes:", row["npy_sha256"] ==
          "436223044176eba5236c933ca85ea83de4057766e7a00e24439bc026dd91c6fd")
    field = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
    nx, ny, nz = row["shape"]
    require((nx,ny,nz) == (560,168,280) and field.shape == (4,nz,ny,nx)
            and field.dtype == np.complex128, "Unexpected Looped field format")
    x = c["lx"]/2*np.sinh(2.9*np.linspace(-1,1,nx))/math.sinh(2.9)
    y = np.linspace(-c["ly"]/2,c["ly"]/2,ny)
    z = c["hs"]*(1-np.sinh(1.45*(1-np.linspace(0,1,nz)))/math.sinh(1.45))
    np.testing.assert_allclose(field[3,-1], np.exp(-1j*(c["kx"]*x[None,:]+c["ky"]*y[:,None])),
                               atol=1.e-13, rtol=0)

    def interpolate(points):
        pts = np.clip(points, [x[0],y[0],z[0]], [x[-1],y[-1],z[-1]])
        np.testing.assert_allclose(pts, points, atol=2.e-14, rtol=0)
        return np.stack([RegularGridInterpolator((z,y,x),a)(pts[:,::-1]) for a in field])

    with np.load(SOURCE.with_suffix(".npz")) as small:
        pts = np.stack(np.meshgrid(*(small[k][::3] for k in "zyx"), indexing="ij"),axis=-1)
        np.testing.assert_allclose(interpolate(pts.reshape(-1,3)[:,::-1]),
                                   small["field"][:,::3,::3,::3].reshape(4,-1), rtol=1.e-11,atol=1.e-13)
    # No omission or renormalization of support in the primary metrics.
    stencil = []
    for axis, point in zip((x, y, z), xyz.T):
        j = np.clip(np.searchsorted(axis,point,side="right")-1,0,len(axis)-2)
        w = np.clip((point-axis[j])/(axis[j+1]-axis[j]),0,1)
        stencil.append(((j,1-w),(j+1,w)))
    zero = np.zeros(len(xyz))
    for i,wi in stencil[0]:
        for j,wj in stencil[1]:
            for k,wk in stencil[2]:
                zero += wi*wj*wk*(field[3,k,j,i] == 0)
    return interpolate(xyz), zero, row


def check_fields(c, xyz, values, tag):
    require(np.isfinite(values).all(), f"{tag} has nonfinite samples")
    require(np.all(np.linalg.norm(values,axis=1)>0), f"{tag} has an empty component")
    require(np.all(abs(values[3,N:])>0), f"{tag} has zero-valued pipe pressure samples")
    x,y,z = xyz[:N].T
    u = values[:3,:N]*(c["p0_pa"]/c["G0_pa"])
    top = abs(z-c["hs"]) < 1e-12
    expected = np.exp(-1j*(c["kx"]*x[top]+c["ky"]*y[top]))
    checks = dict(bottom_abs_m=float(abs(u[:,abs(z)<1.e-12]).max()),
                  x_roller_normal_abs_m=float(abs(u[0,abs(abs(x)-c["lx"]/2)<1.e-12]).max()),
                  y_roller_normal_abs_m=float(abs(u[1,abs(abs(y)-c["ly"]/2)<1.e-12]).max()),
                  mudline_max_abs_q_error=float(abs(values[3,:N][top]-expected).max()))
    if values.shape[1] > N+576:
        # These physical sites occur in both angular/axial resolutions.
        common = values[3,N+576:].reshape(65,512)[::8,::8].ravel()
        checks["max_abs_repeated_ring_q_change"] = float(abs(common-values[3,N:N+576]).max())
    return checks


def force(c, q, theta, ys):
    normal = np.column_stack((np.cos(theta),-np.sin(theta)))
    line = (q.reshape(len(ys),len(theta))@normal)*(c["p0_pa"]*c["pipe_radius"]*2*np.pi/len(theta))
    return np.trapezoid(line, ys, axis=0)


def describe_force(v):
    out = {component: dict(real=float(z.real),imag=float(z.imag),amplitude=float(abs(z)),
                           phase_deg=float(np.angle(z,deg=True)))
           for component,z in zip(("Fx","Fz"),v)}
    out["norm"] = float(np.linalg.norm(v))
    return out


def rel(a,b):
    den = np.linalg.norm(b)
    require(den>0, "Zero normalization for relative error")
    return float(100*np.linalg.norm(a-b)/den)


def errors(a,b,fa,fb,zero):
    out = dict(displacement=rel(a[:3,:N],b[:3,:N]), pressure=rel(a[3,:N],b[3,:N]))
    for name in RINGS:
        if name not in fa or name not in fb:
            continue
        sub = RINGS[name][0]
        p, ref = a[3,sub], b[3,sub]
        x, y = fa[name], fb[name]
        out[name+"wall_pressure"] = rel(p,ref)
        out[name+"pressure_force_xz"] = rel(x,y)
        for d,key in enumerate(("Fx","Fz")):
            out[name+key+"_complex"] = rel(x[d],y[d])
            out[name+key+"_amplitude"] = rel(abs(x[d]),abs(y[d]))
        if zero is not None:
            keep = zero[sub] <= 1.e-12
            out[name+"wall_pressure_no_lbr_zero_support"] = rel(p[keep],ref[keep])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=HERE/"work")
    ap.add_argument("--csv", type=Path, default=HERE/"native.csv")
    ap.add_argument("--out", type=Path, default=HERE/"comparison", help="Output prefix")
    args = ap.parse_args()
    summary = read(COM/"comsol_mesh_sensitivity.json")
    for f in ("cases_manifest.json","eval_grid.npz","log10k_trench_id.txt"):
        require(sha(COM/f) == summary["inputs_sha256"][f], f"Input hash mismatch: {f}")
        if (args.work.parent/f).is_file():
            require(sha(args.work.parent/f) == summary["inputs_sha256"][f], f"Native hash mismatch: {f}")
    require(sha(COM/"comsol_results.npz") ==
            "2059a89143dfc8f5a38409d61ac7a5866f7206df4de0815bd6c82ce2ab040377",
            "Archived samples hash mismatch")
    c = next(a for a in read(COM/"cases_manifest.json")["cases"] if a["case_id"] == CASE)
    for w in (COM/"work", args.work):
        props = dict(s.split("=",1) for s in (w/"inputs/id.properties").read_text().splitlines()
                     if "=" in s and not s.startswith("#"))
        for k in ("case_id","log10k_grid_file","xc","zc","pipe_radius","kx","ky","p0_pa",
                  "G0_pa","nu","storage_pa_inv","gamma_w","period_s","lx","ly","hs"):
            require(props[k]==str(c[k]) if isinstance(c[k],str) else float(props[k])==c[k],
                    f"{w} property mismatch: {k}")
    xyz,mask,rings = coordinates(c,args.work)
    lbr,zero,row = sample_lbr(c,xyz)
    tiers = {}
    for tag in OLD:
        old = summary["cases"][CASE]["tiers"][tag]
        tiers[tag] = dict(dof=old["dofs"], elements=old["tetrahedra"], solve_s=old["solve_s"],
                          weak_residual=old["darcy_checks"]["normalized_weak_mass_residual"],
                          pipe_max_m=old["pipe_trace_max_m"], archived=True)
    with args.csv.open(encoding="utf-8-sig",newline="") as f:
        for rec in csv.DictReader(f):
            tag = rec["tier"]
            require(tag and tag not in tiers and tag!="lbr", f"Repeated/empty tier {tag}")
            meta = {k: typ(rec[k]) for k,typ in (("dof",int),("elements",int),("solve_s",float),
                                                  ("weak_residual",float),("pipe_max_m",float))}
            require(np.isfinite(list(meta.values())).all() and min(meta.values())>=0
                    and min(meta["dof"], meta["elements"])>0, f"Invalid solver metadata for {tag}")
            for key in ("raw_sha256","mph_sha256"):
                if rec.get(key):
                    meta[key]=rec[key]
            tiers[tag] = dict(**meta,archived=False)
    require(len(tiers)>len(OLD), "Expected at least one new native COMSOL output")
    out = dict(case=CASE,lbr_dof=row["dof"],lbr_sha256=row["npy_sha256"],
               soil_points=N,ring_points=576,dense_ring_points=512*65,
               xyz_sha256=sha(args.work/"inputs/id.xyz"),ring_radius_m=c["pipe_radius"]+.0001,
               normalization="100*norm(candidate-reference)/norm(reference), complex phasors,"
               " unweighted soil samples, simultaneous x-z pressure-force components."
               " Adjacent grids use one displacement order. Second field is the denominator.",
               tier_order=list(tiers),tiers=tiers,boundary={},forces_N={},lbr_vs_comsol_pct={},
               comsol_adjacent_pct={},quadrature_change_pct={},lbr_zero_support={})
    arrays = dict(xyz=xyz,soil_count=N,lbr=lbr,lbr_pressure_zero_weight=zero)
    for name,sub in [("soil",slice(0,N)),("ring",RINGS[""][0]),("dense_ring",RINGS["dense_"][0])]:
        wt=zero[sub]
        out["lbr_zero_support"][name]=dict(points=len(wt),touched=int((wt>1.e-12).sum()),
                                           max_weight=float(wt.max()))
    for name,(theta,ys) in rings.items():
        arrays[name+"theta_rad"] = theta
        arrays[name+"y_sections_m"] = ys
    forces={}
    def add(tag,raw):
        arrays[tag]=raw
        out["boundary"][tag]=check_fields(c,xyz,raw,tag)
        forces[tag]={}
        out["forces_N"][tag]={}
        for name,(theta,ys) in rings.items():
            if name=="dense_" and raw.shape[1]==N+576:
                continue
            z=force(c,raw[3,RINGS[name][0]],theta,ys)
            forces[tag][name]=z
            arrays[tag+"_"+name+"force_N"]=z
            out["forces_N"][tag][name+"ring"]=describe_force(z)
        if "dense_" in forces[tag]:
            out["quadrature_change_pct"][tag]=rel(forces[tag][""],forces[tag]["dense_"])
    add("lbr",lbr)
    prior=None
    with np.load(COM/"comsol_results.npz") as saved:
        for tag,meta in tiers.items():
            work=COM/"work" if meta["archived"] else args.work
            filename=work/f"raw/id_{tag}.bin"
            count=N+576 if meta["archived"] else len(xyz)
            require(filename.stat().st_size==4*count*16, f"Unexpected output size: {filename}")
            meta["sha256"]=sha(filename)
            if not meta["archived"]:
                import zipfile
                with zipfile.ZipFile(work/f"models/Trench_{tag}.mph") as model:
                    assert model.testzip() is None
                    for key in ("geometry1.mphbin","mesh1.mphbin","solutionstatic1.mphbin"):
                        assert model.getinfo(key).file_size>0
                    assert hashlib.sha256(model.read("resources/fileResource1.txt")).hexdigest()==summary["inputs_sha256"]["log10k_trench_id.txt"]
            if "raw_sha256" in meta:
                require(meta["raw_sha256"] == meta["sha256"], f"Native sample hash mismatch: {tag}")
            raw=np.fromfile(filename,">c16").astype(complex).reshape(4,count)
            add(tag,raw)
            if meta["archived"]:
                np.testing.assert_array_equal(raw[3,:N],saved[f"id_{tag}_q"][mask])
                np.testing.assert_array_equal(raw[3,N:],saved[f"id_{tag}_qw"].ravel())
                if tag=="fine":
                    np.testing.assert_array_equal(raw[:3,:N],np.stack([saved["id_fine_"+k][mask] for k in "uvw"]))
                    np.testing.assert_allclose(forces[tag][""],saved["id_fine_fp"],rtol=1.e-12)
            out["lbr_vs_comsol_pct"][tag]=errors(lbr,raw,forces["lbr"],forces[tag],zero)
            if prior is not None and prior.startswith("p2")==tag.startswith("p2"):
                out["comsol_adjacent_pct"][prior+"_vs_"+tag]=errors(
                    arrays[prior],raw,forces[prior],forces[tag],None)
            prior=tag
    out["comsol_cross_order_pct"]={}
    for first,second in [("n0","p2f"),("n2","p2f")]:
        if first in tiers and second in tiers:
            out["comsol_cross_order_pct"][first+"_vs_"+second]=errors(
                arrays[first],arrays[second],forces[first],forces[second],None)
    txt=json.dumps(out,indent=2,allow_nan=False)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.out.with_suffix(".npz"),**arrays)
    args.out.with_suffix(".json").write_text(txt+"\n",encoding="utf-8")
    print("LBR vs COMSOL (%)   DOF       u        p     ring p     Fxz    dense p  dense Fxz")
    for tag,s in out["lbr_vs_comsol_pct"].items():
        print(f"{tag:>12} {tiers[tag]['dof']:>10}",*(f"{s[k]:8.5f}" for k in
              ("displacement","pressure","wall_pressure","pressure_force_xz",
               "dense_wall_pressure","dense_pressure_force_xz") if k in s))


if __name__=="__main__":
    main()
