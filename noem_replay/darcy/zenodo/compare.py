"""Cross-check the delivered original Figure 6e fields and compare each release on common coordinates."""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import griddata
root=Path(__file__).resolve().parent
sysdir=root.parent/'systems'
given=np.load(sysdir/'e.npz')
ref=np.load(sysdir/'e_published.npz')['NOEM']
xy=given['xy']
data=given['author']
com=np.load(root.parents[1]/'native'/'flow_e'/'values.npz')['level3'][0,-1681:]
def pct(x,y):
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    return float(100*np.linalg.norm(x-y)/np.linalg.norm(y))
def interp(x,y,g):
    return griddata(x,y,tuple(g),method='linear')
grid=np.mgrid[0:2:300j,0:2:300j]
small=np.mgrid[0:2:20j,0:2:20j]
def metric20(p,fem):
    return pct(interp(grid.reshape(2,-1).T,p.ravel(),small),interp(xy,fem,small))
def run():
    np.testing.assert_allclose(xy,data[:,:2],atol=1.e-14)
    assert abs(pct(com,given['ref'])-.01868659643)<.000001
    original_fem=interp(data[:,:2],data[:,2],grid)
    e300=pct(ref,original_fem)
    e20=metric20(ref,data[:,2])
    print('Published source fields, original 20 and dense 300',e20,e300,flush=True)
    rows=[dict(release='source_data',boundary='published',noem_vs_fem_20_pct=e20,
        noem_vs_fem_300_pct=e300,fem_vs_published_nodes_pct=0.,noem_vs_published_grid_pct=0.,
        fem_vs_comsol_pct=pct(data[:,2],com))]
    files={}
    for case in ('published','demo'):
        for version in ('zenodo','github'):
            d=root/(version+'_'+case)
            z=dict(np.load(d/'fields.npz'))
            m=json.loads((d/'metadata.json').read_text())
            assert m['version']==version and m['case']==case
            assert len(m['changed'])==3
            assert m['archive_sha256']=='24db1bb470a026e034760ef040a45a60c2ce0c6f7b03ba41df71c8ab0eaf5814'
            assert len(z['fem'])==len(z['noem'])==1681
            assert z['noem_grid'].shape==(300,300)
            np.testing.assert_allclose(interp(z['noem_pts'],z['noem_value'],grid),z['noem_grid'],atol=1.e-12)
            assert np.array_equal(z['xy'],xy)
            np.testing.assert_allclose(z['bc'],z['fem'][given['bc']],atol=1.e-5)
            np.testing.assert_allclose(z['bc'],z['noem'][given['bc']],atol=1.e-5)
            nf=int((z['K']==0).sum())
            assert nf==(255 if version=='zenodo' else 400)
            assert m['noem_trace'][-1]<.001 and m['fem_trace'][-1]<.001
            row=dict(release=version,boundary=case,n_nonlinear=nf,
                max_abs_bc_diff_vs_source=float(max(abs(z['bc']-given['boundary'][given['bc']]))),
                noem_steps=len(m['noem_trace']),fem_steps=len(m['fem_trace']),
                noem_vs_fem_20_pct=m['author_metric_pct'],
                noem_vs_fem_300_pct=pct(z['noem_grid'],interp(xy,z['fem'],grid)),
                noem_vs_fem_nodes_pct=pct(z['noem'],z['fem']),
                fem_vs_published_nodes_pct=pct(z['fem'],data[:,2]),noem_vs_published_grid_pct=pct(z['noem_grid'],ref))
            if case=='published':
                row.update(fem_vs_comsol_pct=pct(z['fem'],com),noem_vs_comsol_pct=pct(z['noem'],com),
                    noem_vs_q1_pct=pct(z['noem'],given['ref']),fem_vs_q1_pct=pct(z['fem'],given['ref']))
                if version=='zenodo':
                    assert row['fem_vs_published_nodes_pct']<1.e-6 and row['noem_vs_published_grid_pct']<2.e-5
                    assert abs(row['noem_vs_fem_20_pct']-e20)<2.e-5 and abs(row['noem_vs_fem_300_pct']-e300)<2.e-5
                else:
                    batch=np.load(root.parent/'fields'/'public_e.npz')
                    row.update(scalar_vs_batch_grid_pct=pct(z['noem_grid'],batch['noem_grid']))
                    assert row['scalar_vs_batch_grid_pct']<.001
                    np.testing.assert_allclose(z['fem'],np.load(sysdir/'e_display_audit.npz')['original'],rtol=1.e-12)
            if version=='github':
                earlier=files[('zenodo',case)]
                assert np.array_equal(z['bc'],earlier['bc'])
                row.update(gh_vs_zenodo_fem_nodes_pct=pct(z['fem'],earlier['fem']),
                           gh_vs_zenodo_noem_grid_pct=pct(z['noem_grid'],earlier['noem_grid']))
            rows.append(row)
            files[(version,case)]=z
            print(row,flush=True)
    headers=list(dict.fromkeys(k for r in rows for k in r))
    with (root/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=headers)
        w.writeheader()
        w.writerows(rows)
    print('All four full runs, masks, common boundary inputs, stored fields, 20 and 300 point metrics checked.')
if __name__=='__main__':run()
