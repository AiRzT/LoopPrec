"""Generate same-discretization direct reference fields only. Never used in updates."""
import os,sys,time,hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
import numpy as np
from realistic_3d.realistic_mpm_3d import StretchedMPMGeometry3D,RealisticFlume3DConfig,solve_realistic_freq_exact_3d
from ncs_neuron.double_check import check
from realistic_3d.train_realistic_3d import COMSOL_DIR,load_comsol_benchmark_case
CASES=['sun','id','ood']+[str(i) for i in range(2026121200,2026121224)]
def get_case(name):
    if name in CASES[:3]:
        meta=json.loads((COMSOL_DIR/'cases_manifest.json').read_text(encoding='utf8'))['cases'][CASES.index(name)]
        return load_comsol_benchmark_case(meta)
    with np.load(ROOT/'ncs_validation/holdout/raw'/f'{name}.npz') as data:
        return dict(log10k=data['field'], log10k_grid=tuple(data[z] for z in ['x','y','z','field']),
                    **{k:data[k].item() for k in data.files if data[k].ndim==0})
def run(names):
    geom=StretchedMPMGeometry3D(RealisticFlume3DConfig())
    out=D/'refs'
    out.mkdir(exist_ok=True)
    for name in names:
        p=out/f'{name}.npz'
        if p.is_file():continue
        t=time.perf_counter()
        case=get_case(name)
        result=solve_realistic_freq_exact_3d(geom,case)
        x=np.stack([result[k] for k in 'uvwq'])
        stats=check(case,1,{'direct':x})['direct']
        assert max(stats.values())<3e-4,stats
        np.savez_compressed(p,x=x,**stats)
        print(name,stats,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(CASES[int(sys.argv[1])::int(sys.argv[2])] if len(sys.argv)>1 else CASES)
