"""Check independent residuals and tabulate only matched runs, with all outliers retained."""
import csv
import json
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
D=Path(os.getenv('LBR_RESULTS',ROOT/'ncs_lbr/results'))


def write(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze():
    rows=[]
    for group,n in [('m40',12),('g14',1),('polished',1),('m16',16),('b14',1)]:
        files=sorted((D/group).glob('g*_case*_r1.json'))
        assert len(files)==n,(group,len(files))
        for file in files:
            r=json.loads(file.read_text())
            a=r['audit']
            assert r['passed'] and r['cpu_pass'] and a['fixed_max']==0
            assert max(a['fp64_u'],a['fp64_q'])<=r['tol']
            assert r['dof'] < 4*np.prod(r['shape'])
            assert r['particles']==8*np.prod(np.array(r['shape'])-1)
            assert r['ops'][0][2]>=1
            np.testing.assert_allclose([r['u'],r['q']],[a['fp64_u'],a['fp64_q']],atol=1.e-12,rtol=1e-5)
            for e in r['events']:
                if e['accepted']:
                    assert np.all(np.array(e['candidate'])<np.maximum(r['tol'],e['before']))
                    assert e['gap']<=1e-6
            rows.append(dict(series=group,case='ID' if r['seed']==-1 else 'OOD',scale=r['scale'],
                nodes_xyz='x'.join(map(str,r['shape'])),free_complex=r['dof'],particles=r['particles'],
                surface_points=r['penalty'],method=r['method'],storage=r['style'],restart=r['restart'],
                target=r['tol'],prior_steps=r.get('prior_steps',0),steps=r['steps'],
                prior_s=r.get('prior_s',0),solve_s=r['solve_s'],setup_s=r['setup_s'],mesh_s=r['common_s'],
                peak_GiB=r['peak_GiB'],reserved_GiB=r['reserved_GiB'],
                true_u=r['u'],true_q=r['q'],cpu_u=a['fp64_u'],cpu_q=a['fp64_q'],
                accepted=r['accepted'],attempts=r['attempts'],fast_calls=r['ops'][0][1],
                fp64_calls=r['ops'][0][2],status='pass',raw=file.relative_to(D).as_posix()))
    write('solves.csv',rows)
    pairs=[]
    for x in rows:
        if x['series'] in ('m40','m16','g14') and x['method']!='fixed':
            baseline='b14' if x['series']=='g14' else x['series']
            p=next(y for y in rows if (x['case'],baseline,x['scale'],'fixed')==
                                     (y['case'],y['series'],y['scale'],y['method']))
            assert all(x[k]==p[k] for k in ('target','free_complex','restart','storage'))
            pairs.append(dict(series=x['series'],case=x['case'],scale=x['scale'],method=x['method'],
                steps_baseline=p['steps'],steps=x['steps'],baseline_s=p['solve_s'],solve_s=x['solve_s'],
                speedup=p['solve_s']/x['solve_s'],additional_s=x['solve_s']-p['solve_s']))
    write('paired.csv',pairs)
    print('audited',len(rows),len(pairs),'pairs')
    for r in rows:
        if r['scale']==14: print(r)
    for g in ['m16','m40','g14']:
        for mode in ['lbr','carry','lbr_carry']:
            a=[p['speedup'] for p in pairs if p['series']==g and p['method']==mode]
            if a:
                print(g,mode,len(a),np.median(a),sum(z>1 for z in a))

def convergence():
    cases=json.loads((ROOT/'realistic_3d/comsol_verification/cases_manifest.json').read_text())['cases']
    rows=[]
    for seed,name in [(-1,'Trench3D_ID_Oblique'),(-2,'Trench3D_HardOOD_Oblique')]:
        meta=next(c for c in cases if c['case_id']==name)
        grids={s:np.load(D/f'm40/g{s}_case{seed}_direct_lbr_r1.npz') for s in (4,5,7)}
        if seed==-1:
            grids[14]=np.load(D/'polished/g14_case-1_packed_lbr_r1.npz')
        z,y,x=np.meshgrid(*(grids[4][a] for a in 'zyx'),indexing='ij')
        dist=np.hypot(z-meta['zc'],x-meta['xc'])-meta['pipe_radius']
        common=dist>0.
        for g in grids.values():
            common &= g['active']
            for axis in 'xyz':
                np.testing.assert_array_equal(g[axis],grids[4][axis])
        for s,g in grids.items():
            for target,ref in grids.items():
                if s>=target:continue
                for region,m in [('soil',common),('within_5cm',common & (dist<=.05))]:
                    a,b=g['field'][:,m],ref['field'][:,m]
                    rel=lambda v,w: float(np.linalg.norm(v-w)/np.linalg.norm(w))
                    rows.append(dict(case='ID' if seed==-1 else 'OOD',coarse=s,fine=target,region=region,
                        locations=int(m.sum()),rel_u=rel(a[:3],b[:3]),rel_q=rel(a[3],b[3])))
                    if target==14 or s==5:
                        print(rows[-1])
    write('grid_changes.csv',rows)


if __name__=='__main__':
    analyze()
    convergence()

