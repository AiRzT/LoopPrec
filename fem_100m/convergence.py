"""Compute FEM grid convergence and separate spatial from postprocessing resolution."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from compare_fields import (lbr_source, make, load_case, sample, pressure_force,
                            rel, sha, read, COM)
HERE=Path(__file__).resolve().parent
P=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"verified"
runs=read(P/"run.json")
comp=read(P/"comparison.json")
c=load_case()
samples=np.load(P/"comparison.npz")
n=int(samples["soil_count"])
data={}
fem={}
for l in [3,4,5]:
    tag="fem"+str(l)
    r=runs["levels"][l]
    check=read(P/f"audit{l}.json")
    assert check["case"]==runs["case"]==comp["case"]==c["case_id"]
    assert check["field_sha256"]==r["sha256"]==comp["fem_fields"][tag]["sha256"]
    assert check["mesh_sha256"]==sha(HERE/"mesh.py") and check["audit_cpp_sha256"]==sha(HERE/"audit.cpp")
    assert check["material_sha256"]==sha(COM/c["log10k_grid_file"])
    assert r["dof"]==check["dof"] and check["fixed_max"]<1.e-13
    assert max(check["rel_u"],check["rel_q"])<=r["tol"]<=1.e-8
    f=fem[tag]=make(l)
    f["values"]=np.load(P/f"L{l}.npy",mmap_mode="r")
    assert check["elements"]==r["elements"]==len(f["quad"])*(len(f["y"])-1)
    a=samples[tag]
    force=samples[tag+"_force_N"]
    # Fit scalar quantities of interest, not vector differences.
    data[tag]={"u_rms_m":np.linalg.norm(a[:3,:n])*c["p0_pa"]/c["G0_pa"]/np.sqrt(n),
               "p_rms_Pa":np.linalg.norm(a[3,:n])*c["p0_pa"]/np.sqrt(n),
               "ring_rms_Pa":np.linalg.norm(a[3,n:])*c["p0_pa"]/np.sqrt(a.shape[1]-n),
               "Fx_amplitude_N":abs(force[0]),"Fz_amplitude_N":abs(force[1]),
               "F_joint_norm_N":np.linalg.norm(force)}
assert runs["levels"][5]["dof"]>10**8
# Richardson / three-mesh GCI, refinement r=2 with safety factor 1.25.
gci={}
for name in data["fem5"]:
    v=np.array([a[name] for a in data.values()])
    d1,d2=np.diff(v)
    gci[name]=entry=dict(coarse=v[0],medium=v[1],fine=v[2],
                         monotonically_decreasing_steps=bool(d1*d2>0 and abs(d1)>abs(d2)))
    if entry["monotonically_decreasing_steps"]:
        p=np.log2(abs(d1/d2))
        entry.update(p=p,extrapolated=v[2]+d2/(2**p-1),
                     fine_GCI_percent=125*abs(d2/v[2])/(2**p-1))
# Same 0.1 mm radial offset and integration interval as the legacy COMSOL samples.
lbr=lbr_source(c)
rows=[]
for na,ny in [(64,9),(128,17),(256,33),(512,65),(1024,129)]:
    a=2*np.pi*np.arange(na)/na
    ys=np.linspace(-.42*c["ly"],.42*c["ly"],ny)
    rad=c["pipe_radius"]+.0001
    xyz=np.column_stack([np.tile(c["xc"]-rad*np.cos(a),ny),np.repeat(ys,na),
                         np.tile(c["zc"]+rad*np.sin(a),ny)])
    ring={}
    forces={}
    for tag,src in {**fem,"lbr":lbr}.items():
        v=ring[tag]=sample(src,xyz)[0][3]
        forces[tag]=pressure_force(c,v,a,ys)
        if na==64:
            np.testing.assert_allclose(v,samples[tag][3,n:],atol=1.e-12,rtol=0)
            np.testing.assert_allclose(forces[tag],samples[tag+"_force_N"],atol=1.e-12,rtol=0)
    row=dict(angles=na,sections=ny)
    for tag in forces:
        row[tag+"_ring_rms_Pa"]=float(np.linalg.norm(ring[tag])*c["p0_pa"]/np.sqrt(na*ny))
        row[tag+"_joint_force_N"]=float(np.linalg.norm(forces[tag]))
        for k,q in enumerate(("Fx","Fz")):
            row[f"{tag}_{q}_real_N"]=forces[tag][k].real
            row[f"{tag}_{q}_imag_N"]=forces[tag][k].imag
    for ref,t in [("fem4","fem3"),("fem5","fem4"),("fem5","lbr")]:
        row[t+"_to_"+ref+"_p_pct"]=rel(ring[t],ring[ref])
        row[t+"_to_"+ref+"_force_pct"]=rel(forces[t],forces[ref])
    if rows:
        for tag in ("fem5","lbr"):
            row[tag+"_prev_force_pct"]=rel(prev[tag],forces[tag])
    rows.append(row)
    prev=forces
with (P/"quadrature.csv").open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[-1].keys())
    w.writeheader()
    w.writerows(rows)
refined={}
for metric in ("ring_rms_Pa","joint_force_N"):
    v=np.array([rows[-1][tag+"_"+metric] for tag in fem])
    d1,d2=np.diff(v)
    entry=refined[metric]=dict(coarse=v[0],medium=v[1],fine=v[2])
    if d1*d2>0 and abs(d1)>abs(d2):
        p=np.log2(abs(d1/d2))
        entry.update(p=p,fine_GCI_percent=125*abs(d2/v[2])/(2**p-1))
res=dict(GCI=gci,quadrature=rows,dense_ring_GCI=refined)
(P/"convergence.json").write_text(json.dumps(res,allow_nan=False,indent=2),encoding="utf8")
print(json.dumps(gci,indent=2))
for r in rows:print({k:round(v,7) for k,v in r.items() if not k.endswith("_N")})
