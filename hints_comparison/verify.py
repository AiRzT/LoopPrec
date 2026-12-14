"""Check the saved GPU fields using a second CPU operator and the field references."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,json,csv
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import numpy as np
from ncs_neuron.double_check import check
from realistic_3d.realistic_mpm_3d import RealisticFlume3DConfig,StretchedMPMGeometry3D

def worker(p):
    data=json.loads(p.read_text())
    row=data['rows'][0]
    s,name=row['scale'],row['case']
    with np.load(ROOT/'ncs_validation/holdout/raw'/f'{name}.npz') as f:
        case=dict(log10k=f['field'],log10k_grid=tuple(f[k] for k in ('x','y','z','field')),
                  **{k:f[k].item() for k in f.files if f[k].ndim==0})
    with np.load(p.with_suffix('.npz')) as f:fields=dict(f)
    stats=check(case,s,fields)
    if s==1:
        g=StretchedMPMGeometry3D(RealisticFlume3DConfig())
        info=g.case_masks_and_params(case)
        free=np.stack([info[k] for k in ('u_free','v_free','w_free','flu_free')]).reshape(4,20,12,40)
        with np.load(ROOT/'ablation_4/biot/refs'/f'{name}.npz') as f:ref=f['x'].astype(np.complex128)
    for r in data['rows']:
        k=r['key']
        st=stats[k]
        r.update(**st,checked=max(st.values())<=.003)
        if s==1:
            x=fields[k]
            for key,idx in [('u_pct',slice(None,3)),('q_pct',3)]:
                m=free[idx]
                r[key]=float(100*np.linalg.norm((x[idx]-ref[idx])[m])/np.linalg.norm(ref[idx][m]))
        else:r.update(u_pct='',q_pct='')
        assert r['k']%4==0 and r['fine_mv']>=r['k']+2
    dest=p.with_suffix('.csv')
    with dest.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=data['rows'][0].keys())
        wr.writeheader();wr.writerows(data['rows'])
    return p.name,len(fields),sum(r['checked'] for r in data['rows'])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',default='fg')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    todo=[p for p in (HERE/args.folder).glob('s?_*.json') if not p.with_suffix('.csv').exists()
          or p.stat().st_mtime_ns>p.with_suffix('.csv').stat().st_mtime_ns]
    with ProcessPoolExecutor(args.workers) as ex:
        for x in ex.map(worker,todo):print(x,flush=True)
