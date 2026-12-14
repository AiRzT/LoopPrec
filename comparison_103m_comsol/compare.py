"""Compare stored 103M Looped + LBR and COMSOL solutions on the native COMSOL sample sites.
Run from Looped_MPM_Biot with Python >= 3.11, NumPy >= 2 and SciPy. Reads inputs only.
"""
import hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator

com = Path("realistic_3d/comsol_verification")
src = Path("ncs_lbr/results/polished/g14_case-1_packed_lbr_r1.npy")
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def read(path):
    return json.loads(path.read_text(encoding="utf8"))

row = read(src.with_suffix(".json"))
assert row["seed"] == -1 and row["scale"] == 14 and row["dof"] == 103050746
assert row["method"] == "lbr" and row["passed"] and row["cpu_pass"] and row["tol"] == 1e-10
assert sha(src) == row["npy_sha256"]
field = np.load(src, mmap_mode="r", allow_pickle=False)
nx,ny,nz = row["shape"]
assert (nx,ny,nz) == (560,168,280) and field.shape == (4,nz,ny,nx) and field.dtype == np.complex128
summary = read(com/"comsol_mesh_sensitivity.json")
for f in ["cases_manifest.json","eval_grid.npz","log10k_trench_id.txt"]:
    assert sha(com/f) == summary["inputs_sha256"][f]
assert sha(com/"comsol_results.npz") == "2059a89143dfc8f5a38409d61ac7a5866f7206df4de0815bd6c82ce2ab040377"
case = "Trench3D_ID_Oblique"
c = next(a for a in read(com/"cases_manifest.json")["cases"] if a["case_id"] == case)
props = dict(s.split("=",1) for s in (com/"work/inputs/id.properties").read_text().splitlines())
assert props == {k:str(v) for k,v in c.items()}
assert c["log10k_grid_file"] == "log10k_trench_id.txt"
with np.load(com/"eval_grid.npz") as d:
    Z,Y,X = np.meshgrid(*(d[k+"_nodes"] for k in "zyx"),indexing="ij")
    angles = np.deg2rad(d["theta_wall_deg"])
    ys = d["y_sec"]
mask = np.hypot(X-c["xc"], Z-c["zc"]) >= c["pipe_radius"]
n = int(mask.sum())
theta,sections = np.meshgrid(angles,ys)
radius = c["pipe_radius"] + .0001
ring = np.column_stack([(c["xc"]-radius*np.cos(theta)).ravel(), sections.ravel(),
                        (c["zc"]+radius*np.sin(theta)).ravel()])
xyz = np.fromfile(com/"work/inputs/id.xyz",dtype=">f8").reshape(-1,3)
np.testing.assert_allclose(xyz, np.vstack([np.column_stack([X[mask],Y[mask],Z[mask]]),ring]),rtol=0,atol=1.e-14)
# Native stretched axes as in realistic_3d/realistic_mpm_3d.py.
x = c["lx"]/2 * np.sinh(2.9*np.linspace(-1,1,nx))/math.sinh(2.9)
y = np.linspace(-c["ly"]/2,c["ly"]/2,ny)
z = c["hs"]*(1-np.sinh(1.45*(1-np.linspace(0,1,nz)))/math.sinh(1.45))
np.testing.assert_allclose(field[3,-1],np.exp(-1j*(c["kx"]*x[None,:]+c["ky"]*y[:,None])),atol=1e-13,rtol=0)
def at(points):
    pts = np.clip(points, [x[0],y[0],z[0]], [x[-1],y[-1],z[-1]])
    np.testing.assert_allclose(pts, points, atol=2.e-14, rtol=0)
    return np.stack([RegularGridInterpolator((z,y,x),a)(pts[:,::-1]) for a in field])
# Independent check against 3D samples saved during refinement.
with np.load(src.with_suffix(".npz")) as small:
    check = np.stack(np.meshgrid(*(small[k] for k in "zyx"), indexing="ij"),axis=-1)[::3,::3,::3]
    np.testing.assert_allclose(at(check.reshape(-1,3)[:,::-1]),
                               small["field"][:,::3,::3,::3].reshape(4,-1), rtol=1.e-11,atol=1.e-13)
def observables(a):
    wall = a[3,n:].reshape(theta.shape)
    w = np.column_stack((np.cos(angles),-np.sin(angles)))
    forces = np.trapezoid((wall@w)*(c["p0_pa"]*c["pipe_radius"]*2*np.pi/len(angles)),ys,axis=0)
    return {"displacement":a[:3,:n], "pressure":a[3,:n], "wall_pressure":wall, "pressure_force_xz":forces}
def errors(a,b):
    return {k:float(100*np.linalg.norm(a[k]-v)/np.linalg.norm(v)) for k,v in b.items()}
lbr = observables(at(xyz))
ref = {}
out = dict(case=case, lbr_dof=row["dof"], lbr_sha256=row["npy_sha256"],
           soil_points=n, ring_points=len(ring), radius_m=radius, relative_L2_percent={})
with np.load(com/"comsol_results.npz") as saved:
    for tier in ("coarse","medium","fine"):
        path = com/f"work/raw/id_{tier}.bin"
        raw = np.fromfile(path,dtype=">c16").astype(complex).reshape(4,len(xyz))
        assert np.all(np.isfinite(raw))
        obs = ref[tier] = observables(raw)
        np.testing.assert_array_equal(obs["pressure"],saved[f"id_{tier}_q"][mask])
        np.testing.assert_array_equal(obs["wall_pressure"],saved[f"id_{tier}_qw"])
        if tier == "fine":
            np.testing.assert_array_equal(obs["displacement"],np.stack([saved["id_fine_"+k][mask] for k in "uvw"]))
            np.testing.assert_allclose(obs["pressure_force_xz"],saved["id_fine_fp"],rtol=1.e-12)
        out["relative_L2_percent"][tier] = dict(comsol_dof=summary["cases"][case]["tiers"][tier]["dofs"],
                                               **errors(lbr,obs))
out["comsol_medium_vs_fine_percent"] = errors(ref["medium"],ref["fine"])
# Check whether zero-valued pressure DOFs participate in the interpolation stencil.
# Keep all samples for the primary result. Dropping angles would alter the force quadrature.
stencils = []
for a,p in zip((x,y,z),xyz.T):
    j = np.clip(np.searchsorted(a,p,side="right")-1,0,len(a)-2)
    w = np.clip((p-a[j])/(a[j+1]-a[j]),0,1)
    stencils.append(((j,1-w),(j+1,w)))
zero_share = np.zeros(len(xyz))
for i,wi in stencils[0]:
    for j,wj in stencils[1]:
        for k,wk in stencils[2]:
            zero_share += wi*wj*wk*(field[3,k,j,i]==0)
keep = zero_share[n:].reshape(theta.shape) <= 1.e-12
out["stencil_check"] = dict(soil_touched=int((zero_share[:n]>1.e-12).sum()),
    ring_touched=int((~keep).sum()), max_weight=float(zero_share.max()),
    unaffected_ring_points=int(keep.sum()),
    fine_pressure_percent_unaffected_ring=errors(
        {"q":lbr["wall_pressure"][keep]},{"q":ref["fine"]["wall_pressure"][keep]})["q"])
print(json.dumps(out,indent=2,allow_nan=False))
