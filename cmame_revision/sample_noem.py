"""Extract the exact comparison arrays used by noem_replay/summarize.py."""
from pathlib import Path
import csv
import numpy as np
import scipy.sparse as sp

base = Path(__file__).resolve().parents[1]
N=base/'noem_replay'
h=N/'heat/systems'
j=N/'darcy'
data={}
with (N/'results/vs_comsol.csv').open(encoding='utf-8-sig') as stream:
    meta={(r['case'],r['method']):r for r in csv.DictReader(stream)}
for case in ['fig4b','fig4c','fig5b','heat_100','flow_b','flow_e']:
    k=case[-1]
    native=np.load(N/'native'/case/'values.npz')
    ref=native['level3'][0]
    if case.startswith('flow'):
        grid=np.load(j/'systems'/(k+'.npz'))
        ref=ref[-1681:]
        points=grid['xy']
        scalar=grid['boundary'].copy()
        scalar[grid['free']]=np.load(N/'loop'/('6'+k+'.npz'))['loop_lbr']
        pub,retrained=[np.load(j/'fields'/(tag+'_'+k+'.npz'))['pressure'] for tag in ['public','weights']]
        key='NOEM_weights'
    else:
        points=native['points']
        scalar=np.load(N/'loop'/(case+'.npz'))['loop_lbr']
        if case.startswith('fig'):
            raw=np.load(h/(case+'_xlsx_trace_100.npz'))
            np.testing.assert_allclose(raw['pts'],points)
            pub=raw['full']
        else:
            raw=np.load(h/(case+'_grid.npz'))
            np.testing.assert_allclose(raw['points'],points)
            pub=raw['noem']
            v=np.load(h/(case+'_fields.npz'))
            z=np.empty(len(v['xy']))
            z[v['free']]=scalar
            z[v['fixed']]=v['bc']
            scalar=sp.load_npz(h/(case+'_P.npz'))@z
        retrained=np.load(h/(case+'_hc.npz'))['grid']
        key='NOEM_HC_new'
    x,ix=np.unique(points[:,0],return_inverse=True)
    y,iy=np.unique(points[:,1],return_inverse=True)
    assert len(x)==len(y) and len(np.unique(ix+len(x)*iy))==len(points)
    fields=np.full((4,len(y),len(x)),np.nan)
    for i,(name,arr) in enumerate(zip(['ref','NOEM_public',key,'loop_lbr'],[ref,pub,retrained,scalar])):
        if i:
            row=meta[case,name]
            if row['solver_pass']=='0':continue
            err=100*np.linalg.norm(arr-ref)/np.linalg.norm(ref)
            assert np.isclose(err,float(row['rel_pct']),rtol=1e-8,atol=1e-10),(name,case,err)
        fields[i,iy,ix]=arr
    data[case]=fields
    print(case, len(points),np.nanmin(fields),np.nanmax(fields))
np.savez_compressed(base/'manuscript/figure_data/noem_fields.npz',**data)
