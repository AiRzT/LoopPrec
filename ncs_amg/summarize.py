"""Validate matched trials, summarize timing and memory. No GPU required."""
from pathlib import Path
from statistics import median
import csv
import json
import sys

D = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results'
slots = {r['scale']:r for r in json.loads((D/'structural_slots.json').read_text())}
assert not slots[14]['int32_ok'] and slots[14]['dof']==103050746
rows = []
summary = []
pairs = []
layout = []
names = {-1:'ID',-2:'OOD'}


def table(name, values):
    assert values
    with (D/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)


def record(s,c,solver,group):
    path = D/group
    runs = []
    for i in (1,2,3):
        file = path/f'g{s}_case{c}_{solver}_r{i}.json'
        r = json.loads(file.read_text())
        assert (s,c,i,solver)==(r['scale'],r['case'],r['rep'],r['solver'])
        assert r['tol']==1e-8 and r['restart']==16 and r['passed'] and r['cpu_pass']
        assert r['audit']['fixed_max']==0 and r['audit']['threads']==3
        assert max(r['u'],r['q'],r['audit']['fp64_u'],r['audit']['fp64_q'])<=1e-8
        assert r['history'][-1][0]==r['steps'] and not r['z_host']
        if solver=='amg':
            assert r['probe_error']<1e-9 and r['style']=='csr'
            if c==-1:
                assert r['nnz']==slots[s]['slots'] and r['dof']==slots[s]['dof']
        else:
            assert r['style']==('direct' if group=='direct' else 'packed')
            assert r['env']['weights_sha256']=='94e47670bc99667f66afd688cb2033f09278571f73343db8551facab948e9a5f'
        runs.append(r)
        rows.append(dict(case=names[c], scale=s, dof=r['dof'], solver=solver, storage=r['style'],
                         rep=i, steps=r['steps'], solve_s=r['solve_s'], mesh_s=r['common_s'],
                         setup_s=r['setup_s'], solve_peak_GiB=r['peak_GiB'],
                         setup_peak_GiB=r['setup_peak_GiB'], reserved_GiB=r['reserved_GiB'],
                         host_high_water_GiB=r['process_peak_rss_GiB'], u=r['u'],q=r['q'],
                         cpu_u=r['audit']['fp64_u'],cpu_q=r['audit']['fp64_q'],
                         fixed_max=r['audit']['fixed_max'], probe=r.get('probe_error',''),
                         raw=file.relative_to(D).as_posix()))
    def values(k):
        return [r[k] for r in runs]
    t=median(values('solve_s'))
    r=runs[0]
    result=dict(case=names[c], scale=s, dof=r['dof'], solver=solver, storage=r['style'],
                steps=median(values('steps')), mesh_s=r['common_s'], setup_s=r['setup_s'],
                solve_s=t, solve_min_s=min(values('solve_s')), solve_max_s=max(values('solve_s')),
                one_system_s=r['common_s']+r['setup_s']+t, solve_peak_GiB=max(values('peak_GiB')),
                setup_peak_GiB=r['setup_peak_GiB'], reserved_GiB=max(values('reserved_GiB')),
                host_high_water_GiB=max(values('process_peak_rss_GiB')),
                max_cpu_u=max(v['audit']['fp64_u'] for v in runs),
                max_cpu_q=max(v['audit']['fp64_q'] for v in runs))
    summary.append(result)
    return r, result


for s in [4,5,7]:
    for c in [-1,-2]:
        a,amg=record(s,c,'amg','matched')
        b,lbr=record(s,c,'lbr','matched')
        def same(v):
            for k in ['shape','dof','penalty','particles','problem','contrast','restart','tol','cap']:
                assert v[k]==a[k]
            for k in a['env']:
                assert a['env'][k]==v['env'][k]
            for k in ['bu','bq']:
                assert abs(a[k]-v[k])<=1e-12*abs(a[k])
            for i in [1,2]:
                assert abs(v['history'][0][i]-a['history'][0][i])<=1e-12*abs(a['history'][0][i])
        same(b)
        pair=dict(case=names[c],scale=s,dof=a['dof'])
        for k in ['solve_peak_GiB','host_high_water_GiB','solve_s','one_system_s']:
            pair['lbr_'+k]=lbr[k]
            pair['amg_'+k]=amg[k]
            pair['amg_over_lbr_'+k]=amg[k]/lbr[k]
        pair['gpu_reduction_pct']=100*(1-lbr['solve_peak_GiB']/amg['solve_peak_GiB'])
        pairs.append(pair)
        if s==7:
            v,direct=record(s,c,'lbr','direct')
            same(v)
            v,fixed=record(s,c,'fixed','matched')
            same(v)
            layout.append(dict(case=names[c],scale=s,dof=a['dof'],
                amg_full_GiB=amg['solve_peak_GiB'],lbr_full_GiB=direct['solve_peak_GiB'],
                lbr_packed_GiB=lbr['solve_peak_GiB'],fixed_packed_GiB=fixed['solve_peak_GiB'],
                amg_s=amg['solve_s'],lbr_full_s=direct['solve_s'],lbr_packed_s=lbr['solve_s'],
                fixed_packed_s=fixed['solve_s']))
assert len(rows)==48
table('runs.csv',rows)
table('summary.csv',summary)
table('pairs.csv',pairs)
table('storage.csv',layout)
print('verified',len(rows),'solutions,',len(pairs),'pairs,',len(layout),'storage tests')
print('max CPU residuals',max(r['cpu_u'] for r in rows),max(r['cpu_q'] for r in rows))
print('max operator error',max(r['probe'] or 0 for r in rows))
for r in pairs:
    print(r['case'],r['scale'],*(round(v,4) for k,v in list(r.items())[3:]))
print('storage:')
for r in layout:
    print(r['case'],*(round(v,4) for k,v in list(r.items())[3:]))

