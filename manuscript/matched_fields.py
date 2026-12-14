"""Pair the archived LoopPrec and COMSOL fields on the published observation grid."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "realistic_3d"
FEM = PROJECT / "comsol_verification"
RESULTS = PROJECT / "results"
OUT = HERE / "figures"
CASES = json.loads((FEM / "cases_manifest.json").read_text())["cases"]
KEYS = ("sun", "id", "ood", "time")
NAMES = ("Sun flume, uniform sand", "Oblique trench, 404-fold contrast",
         "Oblique trench, 840-fold contrast", "Cyclic trench, 574-fold contrast")
FRAME = 18  # t/T=2.25. Saved every other step, including the initial condition.

def grid(a):
    return tuple(a[f"{d}_nodes"] for d in "zyx")

def pair_fields():
    coords = grid(np.load(FEM/"eval_grid.npz"))
    native = grid(np.load(RESULTS/"realistic_mpm_3d_refs.npz"))
    comsol = np.load(FEM/"comsol_results.npz")
    learned = np.load(RESULTS/"realistic_3d_operator_preds.npz")
    z, y, x = np.meshgrid(*coords, indexing="ij")
    expected = [(1.531,2.072),(.710,1.835),(1.732,2.463),(2.085,2.775)]
    for i,(tag,case) in enumerate(zip(KEYS,CASES)):
        transient = tag=="time"
        soil = np.hypot(x-case["xc"],z-case["zc"]) >= case["pipe_radius"]
        com = tag+"_fine_"
        op = tag+("_k16_" if transient else "_k20_")
        # Move any time index to the final dimension. H8 interpolation acts
        # on the complex components before any nonlinear magnitude is taken.
        def get(a):
            return a.transpose(1,2,3,0) if transient else a[:,:,:,None]
        ref = np.stack([get(comsol[com+f+("_hist" if transient else "")]) for f in "quvw"],axis=-1)
        raw = np.stack([get(learned[op+f]) for f in "quvw"],axis=-1)
        pred = RegularGridInterpolator(native,raw)((z,y,x))
        assert np.isfinite(pred[soil]).all() and np.isfinite(ref[soil]).all()
        def rel(a,b,idx):
            return 100*np.linalg.norm((a-b)[soil][:,idx,:].ravel())/np.linalg.norm(b[soil][:,idx,:].ravel())
        for j,sl in enumerate((slice(0,1),slice(1,4))):
            score=rel(pred[...,sl],ref[...,sl],slice(1,None) if transient else slice(None))
            print(tag,("pressure","displacement")[j],"pooled",score)
            np.testing.assert_allclose(score,expected[i][j],rtol=0,atol=.00055)
        index=FRAME if transient else 0
        samples=[r[...,index,:] for r in (ref,pred)]
        delta=samples[1]-samples[0]
        q=[r[...,0].real for r in samples]+[abs(delta[...,0])]
        uscale=1e6*case["p0_pa"]/case["G0_pa"]
        u=[np.linalg.norm(r[...,1:],axis=-1)*uscale for r in (*samples,delta)]
        labels=[100*np.linalg.norm(delta[soil][:,s])/np.linalg.norm(samples[0][soil][:,s]) for s in (0,slice(1,None))]
        yield (case,coords,soil,q,u,labels)

if __name__=="__main__":
    for c,axes,mask,q,u,err in pair_fields():
        print("snapshot",err)
        for r in q+u:
            print(np.round(np.percentile(r[mask],[0,50,90,99,100]),5))
