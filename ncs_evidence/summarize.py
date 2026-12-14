"""Recompute all paired estimates from the instrumented runs. No unpaired speedups."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent

def alignment():
    a=pd.concat([pd.read_csv(D/f'alignment_{k}.csv') for k in ('biot','transfer')])
    assert len(a)==1200
    b=a.pivot(index=['kind','grid','case','sweeps'],columns='trial',values='residual_sq_ratio')
    assert b.notna().all().all()
    p=a[a.trial=='JJN'].set_index(['kind','grid','case','sweeps'])
    b['gain']=1-b.JJN/b.JJ
    b['win2']=b.JN<b.JJ
    b['win3']=b.JJN<b.JJJ
    b['all_drop']=p.all_drop
    assert b.gain.min()>-1.e-10
    b.to_csv(D/'projections.csv')
    b.groupby(['kind','sweeps']).agg(n=('JJ','size'),gain=('gain','median'),p10=('gain',lambda s:s.quantile(.1)),p90=('gain',lambda s:s.quantile(.9)),win2=('win2','sum'),win3=('win3','sum'),all_drop=('all_drop','sum')).to_csv(D/'projection_summary.csv')
    d=pd.read_csv(D/'transfer/by_case.csv')
    assert len(d)==468
    d=d[d.method.isin(['fg_hybrid','fg_jac3'])]
    c=d.pivot(index=['kind','grid','case'],columns='method',values=['time_s','step','by_20_worst_pct','pass_target','strict']).astype(float)
    assert c.pass_target.min().min()==1
    ratios=[]
    for what in ('step','time_s','by_20_worst_pct'):
        r=c[what]
        x=r.fg_jac3/r.fg_hybrid
        for k,arr in [('all',x),*x.groupby(level='kind')]:
            ratios.append(dict(outcome=what,kind=k,n=len(arr),JJJ_over_JNJ=arr.median(),wins=(arr>1).sum()))
    pd.DataFrame(ratios).to_csv(D/'transfer_effects.csv',index=False)

def scale():
    parts=[]
    plans=[('runs',8,[2,3,4]),('placement',6,[3,4]),('confirm',12,[4]),('cost',3,[4])]
    import sys
    for run,n,grids in plans[:2 if '--initial' in sys.argv else 4]:
        folder=D/'scale'/run
        e=pd.read_csv(folder/'all.csv',dtype={'case':str},float_precision='round_trip')
        raw=[]
        files = sorted(folder.glob('r*_s*.json'))
        trials = ([json.loads(f.read_text()) for f in files] if files
                  else json.loads((folder/'recorded_trials.json').read_text()))
        for x in trials:
            assert max(x['graph_probe'])<1e-4
            rr=x['rows']
            assert len(rr)==3 and sorted([q['steps'] for q in rr])==[q['steps'] for q in rr]
            raw.extend(rr)
        pd.testing.assert_frame_equal(e,pd.DataFrame(raw).sort_values(['rep','scale','case','tag','tau'],ascending=[True,True,True,True,False]).reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1.e-10,atol=1.e-15)
        assert (e[['cpu_u','cpu_q']].max(axis=1).le(e.tau)==e.passed).all()
        assert e.bc_max.max()==0 and e.gap.max()<1.e-10
        assert len(e)==n*(8 if run=='cost' else 4)*len(grids)*3
        assert sorted(e.scale.unique())==grids
        assert (e.groupby(['case','scale','tau']).tag.nunique()==n).all()
        assert (e.loc[~e.passed,'steps']==e.loc[~e.passed,'cap']).all()
        e['experiment']=run
        parts.append(e)
    a=pd.concat(parts,ignore_index=True)
    if len(parts)==4:
        assert not set(parts[2].case).intersection(parts[0].case)
        # Always match a comparator to runs from the same experimental round.
        pool=pd.concat([parts[0].query('scale==4'),parts[2][parts[2].tag.isin(parts[0].tag.unique())]],ignore_index=True)
        assert (pool.groupby(['tag','tau']).case.nunique()==8).all() and len(pool)==192
        pool['experiment']='pooled'
        common=set(parts[1].tag)&set(parts[2].tag)
        place=pd.concat([v[(v.scale==4)&v.tag.isin(common)] for v in parts[1:3]],ignore_index=True)
        assert (place.groupby(['tag','tau']).case.nunique()==8).all() and len(place)==96
        place['experiment']='pooled_base'
        assert set(place.case)==set(parts[3].case)
        z=place.merge(parts[3],on=['case','tag','tau'],suffixes=['_previous','_cost'])
        assert len(z)==48
        z['time_ratio']=z.solve_s_cost/z.solve_s_previous
        z[['case','tag','tau','steps_previous','steps_cost','time_ratio']].to_csv(D/'scale/cost_repeats.csv',index=False)
        pd.concat([pool,place],ignore_index=True).to_csv(D/'scale/pooled.csv',index=False)
        datasets=pd.concat([a,pool,place],ignore_index=True)
    else:datasets=a
    datasets['msec_per_step']=datasets.solve_s*1000/datasets.steps
    keys=['experiment','scale','tau']
    medians=[]
    pairs=[]
    for key,x in datasets.groupby(keys):
        b=dict(zip(keys,key))
        for name,g in x.groupby('tag'):
            n=int(g.passed.sum())
            y=dict(**b,tag=name,cases=len(g),passed=n,dof_min=g.dof.min(),dof_max=g.dof.max(),
                   max_gpu_gib=g.peak_gib.max(),setup_med_s=g.setup_s.median(),common_med_s=g.build_s.median())
            for v in ('steps','solve_s','method_s','total_s','nn_calls','msec_per_step'):
                y[v]=g[v].median() if n==len(g) else np.nan
            medians.append(y)
        for name in ('loop','bottom','bottom6','add'):
            if name not in x.tag.values:continue
            left=x[x.tag==name].set_index('case')
            for other,g in x.groupby('tag'):
                if name==other:continue
                right=g.set_index('case').reindex(left.index)
                assert left.dof.equals(right.dof)
                ok=left.passed & right.passed
                for v in ('steps','solve_s','method_s','total_s'):
                    r=right[v]/left[v]
                    pairs.append(dict(**b,candidate=name,comparator=other,outcome=v,
                        both=int(ok.sum()),wins=int(((r>1)&ok).sum()),ties=int(((r==1)&ok).sum()),
                        ratio=r.median() if ok.all() else np.nan,minimum=r.min() if ok.all() else np.nan,
                        maximum=r.max() if ok.all() else np.nan))
    pd.DataFrame(medians).to_csv(D/'scale/summary.csv',index=False)
    pd.DataFrame(pairs).to_csv(D/'scale/paired.csv',index=False)
    k=['scale','tag','case','tau']
    merged=parts[0].merge(parts[1],on=k,suffixes=['_a','_b'])
    assert len(merged)==48
    merged['step_delta']=merged.steps_b-merged.steps_a
    merged['solve_ratio']=merged.solve_s_b/merged.solve_s_a
    merged[k+['step_delta','solve_ratio']].to_csv(D/'scale/repeats.csv',index=False)
    print('paths',len(a)//3,'events',len(a),'max residual gap',a.gap.max(),'max BC',a.bc_max.max(),'timing repeat range',merged.solve_ratio.min(),merged.solve_ratio.max())
if __name__=='__main__':
    import sys
    alignment()
    if '--projection-only' not in sys.argv:scale()
