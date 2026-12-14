"""Compare the earlier self-developed H8 solution, as a candidate only, against native COMSOL.
No H8 values are used to compute the Looped vs COMSOL reference comparisons.
"""
from pathlib import Path
import json, csv, hashlib
import numpy as np
P=Path(__file__).resolve().parent
R=P.parent
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def rel(a,b):return float(100*np.linalg.norm(a-b)/np.linalg.norm(b))
def force(a,theta,y):
    p=a[3,6048:6624].reshape(9,64)
    traction=(p@np.column_stack([np.cos(theta),-np.sin(theta)]))*(pressure*radius*2*np.pi/64)
    return np.trapezoid(traction,y,axis=0)
def delta(a,b):
    return {"soil_u":rel(a[:3,:6048],b[:3,:6048]),"soil_p":rel(a[3,:6048],b[3,:6048]),
            "ring_p":rel(a[3,6048:6624],b[3,6048:6624]),
            "joint_force":rel(force(a,theta,y),force(b,theta,y))}
case=next(c for c in read(P/"cases_manifest.json")["cases"] if c["case_id"]=="Trench3D_ID_Oblique")
pressure,radius=case["p0_pa"],case["pipe_radius"]
archive=R/"fem_100m/verified"
with np.load(archive/"comparison.npz") as f:
    h8=f["fem5"]
    xyz=f["xyz"]
    theta=f["theta_rad"]
    y=f["y_sections_m"]
    lbr=f["lbr"]
assert sha(archive/"L5.npy")==read(archive/"audit5.json")["field_sha256"]==read(archive/"comparison.json")["fem_fields"]["fem5"]["sha256"]
np.testing.assert_allclose(xyz,np.fromfile(P/"work/inputs/id.xyz",">f8").reshape(-1,3)[:6624],rtol=0,atol=1e-14)
b=read(P/"comparison.json")
checks={}
with np.load(P/"comparison.npz") as pts:
    np.testing.assert_allclose(pts["lbr"][:,:6624],lbr,atol=1e-13,rtol=1e-11)
    for row in csv.DictReader((P/"native.csv").open()):
        t=row["tier"]
        assert row["raw_sha256"]==sha(P/f"work/raw/id_{t}.bin")
        assert row["mph_sha256"]==sha(P/f"work/models/Trench_{t}.mph")
        data=pts[t]
        w=b["lbr_vs_comsol_pct"][t]
        np.testing.assert_allclose(list(delta(lbr,data).values()),[w[k] for k in
            ("displacement","pressure","wall_pressure","pressure_force_xz")],atol=1.e-10,rtol=1.e-10)
        checks[t]=dict(dof=int(row["dof"]),h8_vs_comsol_pct=delta(h8,data))
        print(t,checks[t])
(P/"h8_secondary.json").write_text(json.dumps(checks,indent=2,allow_nan=False))
