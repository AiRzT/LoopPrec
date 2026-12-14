"""Reconstruct all systems and score saved fields, no training or GPU required."""
import os,sys
sys.dont_write_bytecode=True
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
from pathlib import Path
import csv,json,hashlib,argparse
from collections import defaultdict
import numpy as np
import scipy.sparse as sp
from equations import Q1,System,PHYSICS,MATERIALS,LOADS,NU,norm

D=Path(__file__).resolve().parent
ROOT=D.parents[1]

def read(p):
    with p.open(encoding='utf8') as fp:return list(csv.DictReader(fp))

def save(p,rows):
    with p.open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def alternate(mesh):
    """Rebuild element operators from engineering strains and [0,1]^3 quadrature."""
    C=np.zeros((6,6))
    C[:3,:3]=NU
    np.fill_diagonal(C[:3,:3],1.-NU)
    C[3:,3:]=np.eye(3)*(.5-NU)
    C/=((1.+NU)*(1.-2.*NU))
    loc=mesh.xyz[:,mesh.cells[0]]/mesh.h[:,None]
    pts,weights=np.polynomial.legendre.leggauss(2)
    xyz=(pts+1.)/2.
    H=np.zeros_like(mesh.H);K=np.zeros_like(mesh.K)
    M=np.zeros_like(mesh.M);Q=np.zeros_like(mesh.B)
    for i,j,k in np.ndindex((2,2,2)):
        q=xyz[[i,j,k]][:,None]
        p=np.where(loc>.5,q,1.-q)
        a=np.prod(p,axis=0)
        g=(2*loc-1)*a[None,:]/(mesh.h[:,None]*p)
        B=np.zeros((6,24))
        for d in range(3):
            B[d,8*d:8*(d+1)]=g[d]
            v=(d+1)%3
            B[d+3,8*d:8*(d+1)]=g[v]
            B[d+3,8*v:8*(v+1)]=g[d]
        wt=np.prod(mesh.h)*np.prod(weights[[i,j,k]])/8.
        H+=wt*B.T@C@B
        Q+=wt*np.outer(a,B[:3].sum(axis=0))
        M+=wt*np.outer(a,a)
        K+=wt*g.T@g
    diff=max(norm(u-v)/norm(v) for u,v in [(H,mesh.H),(K,mesh.K),(M,mesh.M),(Q,mesh.B)])
    assert diff<1.e-12
    mesh.H,mesh.B,mesh.K,mesh.M=H,Q,K,M
    return diff

def fieldmax(r):
    return max(float(r[k]) for k in ('u_pct','scalar_pct') if r[k]!='')
def med(seq):
    a=[float(v) for v in seq if v!='']
    return float(np.median(a)) if a else ''

def audit(directory):
    out=D/directory
    meta=json.loads((out/'environment.json').read_text(encoding='utf8'))
    name='x'.join(str(n) for n in meta['grid_xyz'])
    for rel,h in meta['sha256'].items():
        assert h==hashlib.sha256((ROOT/rel).read_bytes()).hexdigest(),rel
    mesh=Q1(tuple(meta['grid_xyz']))
    diff=alternate(mesh)
    patch=mesh.patch()
    tau=meta['target'];strict=meta['strict']
    cal=read(out/'calibration.csv')
    gain={r['kind']:r['method'] for r in cal if r['chosen']=='True'}
    for kind in PHYSICS:
        candidates=[q for q in cal if q['kind']==kind]
        assert len(candidates)==5
        win=min(candidates,key=lambda r:(r['passed']!='True',int(r['step']),float(r['residual'])))
        assert gain[kind]==win['method']
    runs=read(out/'runs.csv')
    cases=read(out/'systems.csv')
    series=defaultdict(list)
    for r in runs:
        series[(r['case'],r['method'])].append(r)
    compact=[]
    ref_max=0.
    max_diff=0.
    nchecked=0
    with np.load(out/'fields.npz') as f:
        for kind in PHYSICS:
            methods=list(dict.fromkeys(meta['methods']+[gain[kind]]))
            for mat in MATERIALS:
                s=System(mesh,kind,mat)
                for load in LOADS:
                    case=kind+'_'+mat+'_'+load
                    info=[r for r in cases if r['case']==case]
                    assert len(info)==1
                    assert (int(info[0]['n_u']),int(info[0]['n_scalar']))==(s.n_u,s.n_s)
                    if kind=='thermoelasticity':
                        assert min(float(info[0][k]) for k in ('feedback_temperature_pct',
                                   'feedback_displacement_pct','interior_heat_stress_pct'))>0
                    ref=f[case+'__reference']
                    b=s.rhs(load)
                    def check(x):
                        h=b-s.A@x
                        return max(norm(h[sl])/norm(b[sl]) for sl in s.blocks)
                    ref_max=max(ref_max,check(ref))
                    for mode in methods:
                        seq=series[case,mode]
                        steps=[int(r['step']) for r in seq]
                        assert steps==sorted(set(steps)) and steps[0]==1
                        assert sum(r['final']=='True' for r in seq)==1 and seq[-1]['final']=='True'
                        passed=[r for r in seq if float(r['residual'])<=tau]
                        first=passed[0] if passed else None
                        last=seq[-1]
                        assert last['status'] in ('strict','diverged') or int(last['step'])==meta['limit']
                        for r in seq:
                            assert (r['first_pass']=='True')==(r is first)
                            assert (r['calibrated_choice']=='True')==(gain[kind]==mode)
                            assert (r['status']=='strict')==(float(r['residual'])<=strict)
                            if r['saved']!='True': continue
                            nchecked+=1
                            x=f[f"{case}__{mode}__{r['step']}"]
                            val=check(x)
                            max_diff=max(max_diff,abs(val-float(r['residual']))/max(1.,val))
                            np.testing.assert_allclose(val,float(r['residual']),atol=3.e-12,rtol=1.e-9)
                            assert (val<=tau)==(float(r['residual'])<=tau)
                            assert (val<=strict)==(r['status']=='strict')
                            for k,v in s.errors(x,ref).items():
                                if v!='':np.testing.assert_allclose(v,float(r[k]),rtol=1.e-10,atol=2.e-12)
                        record=dict(grid=name,case=case,kind=kind,method=mode,selected=mode==gain[kind],
                            pass_target=first is not None,strict=last['status']=='strict',
                            divergent=last['status']=='diverged',
                            step=first['step'] if first else '',time_s=first['total_s'] if first else '',
                            mv=first['matvecs'] if first else '',u_pct=first['u_pct'] if first else '',
                            scalar_pct=first['scalar_pct'] if first else '',
                            worst_pct=fieldmax(first) if first else '',finish_step=last['step'],
                            finish_residual=last['residual'],finish_time_s=last['total_s'],
                            finish_worst_pct=fieldmax(last))
                        for k in (20,64,256):
                            a=next((q for q in seq if int(q['step'])==k),None)
                            if a is None and int(last['step'])<k and last['status']=='strict':a=last
                            record[f'by_{k}_worst_pct']=fieldmax(a) if a else ''
                        compact.append(record)
        assert len(f.files)==nchecked+len(cases)
    assert ref_max<1.e-10 and len(compact)==len(series)
    print(name,'independent elements',diff,'ref max',ref_max,'total runs',len(compact),
          'candidate fields checked',nchecked,'max normalized residual difference',max_diff)
    checks=dict(grid=name,max_element_relative_diff=diff,patch=patch,direct_max_residual=ref_max,
              runs=len(compact),candidate_fields=nchecked,reference_fields=len(cases),
              normalized_residual_difference=max_diff)
    return compact,checks

def summarize(compact):
    summary=[]
    keys=sorted(set((r['grid'],r['kind'],r['method']) for r in compact))
    for grid,kind,mode in keys:
        rows=[r for r in compact if (r['grid'],r['kind'],r['method'])==(grid,kind,mode)]
        assert len(rows)==6
        passed=[r for r in rows if r['pass_target']]
        strict=[r for r in rows if r['strict']]
        row=dict(grid=grid,kind=kind,method=mode,n=len(rows),
             pass_target=len(passed),strict=len(strict),diverged=sum(r['divergent'] for r in rows),
             med_steps=med(r['step'] for r in passed),med_mv=med(r['mv'] for r in passed),
             med_time_s=med(r['time_s'] for r in passed),
             med_u_pct=med(r['u_pct'] for r in passed),med_scalar_pct=med(r['scalar_pct'] for r in passed),
             max_worst_pct=max((r['worst_pct'] for r in passed),default=''),
             med_strict_steps=med(r['finish_step'] for r in strict),
             med_strict_time_s=med(r['finish_time_s'] for r in strict))
        for k in (20,64,256):
            v=[r[f'by_{k}_worst_pct'] for r in rows if r[f'by_{k}_worst_pct']!='']
            row[f'by_{k}_error_le3pct']=sum(a<=3. for a in v)
            row[f'by_{k}_all_median_pct']=med(v) if len(v)==6 else ''
        summary.append(row)
    return summary

def paired(compact):
    """Same case comparisons. Never assign a fictitious time to a failed solve."""
    rows=[]
    for grid in sorted({r['grid'] for r in compact})+['all']:
        for kind in list(PHYSICS)+['all']:
            group=[r for r in compact if r['grid'] in (grid,) or grid=='all']
            group=[r for r in group if r['kind']==kind or kind=='all']
            by={(r['grid'],r['case'],r['method']):r for r in group}
            for challenger,base in [('fg_net','fg_jac'),('fg_hybrid','fg_jac3'),
                                  ('fg_hybrid','fg_jac2'),('fg_hybrid','fg_amg'),
                                  ('fg_hybrid','fg_ilu'),('fg_add4','fg_add'),
                                  ('raw_damped','raw_jac025')]:
                aa=[a for a in group if a['method']==challenger]
                pairs=[(a,by[a['grid'],a['case'],base]) for a in aa]
                good=[(a,b) for a,b in pairs if a['pass_target'] and b['pass_target']]
                fixed=[(a,b) for a,b in pairs if a['by_20_worst_pct']!='' and b['by_20_worst_pct']!='']
                row=dict(grid=grid,kind=kind,method=challenger,baseline=base,n=len(pairs),
                     passed=sum(a['pass_target'] for a,b in pairs),
                     baseline_passed=sum(b['pass_target'] for a,b in pairs),paired_pass=len(good),
                     strict=sum(a['strict'] for a,b in pairs),
                     baseline_strict=sum(b['strict'] for a,b in pairs),
                     wins_fewer_steps=sum(int(a['step'])<int(b['step']) for a,b in good),
                     wins_faster=sum(float(a['time_s'])<float(b['time_s']) for a,b in good),
                     paired_median_steps_ratio=med(float(b['step'])/float(a['step']) for a,b in good),
                     paired_median_time_ratio=med(float(b['time_s'])/float(a['time_s']) for a,b in good),
                     paired20=len(fixed),
                     wins_error20=sum(a['by_20_worst_pct']<b['by_20_worst_pct'] for a,b in fixed),
                     paired_median_error20_ratio=med(b['by_20_worst_pct']/a['by_20_worst_pct'] for a,b in fixed))
                rows.append(row)
    return rows

def overall(compact):
    result=[]
    for mode in sorted({r['method'] for r in compact}):
        a=[r for r in compact if r['method']==mode]
        p=[r for r in a if r['pass_target']]
        st=[r for r in a if r['strict']]
        result.append(dict(method=mode,n=len(a),pass_target=len(p),strict=len(st),
                           diverged=sum(r['divergent'] for r in a),
                           fields_le3_at_64=sum(r['by_64_worst_pct']!='' and r['by_64_worst_pct']<=3 for r in a),
                           med_step_pass=med(r['step'] for r in p),
                           med_ms_pass=med(1000.*float(r['time_s']) for r in p),
                           med_worst_pct_pass=med(r['worst_pct'] for r in p),
                           max_worst_pct_pass=max((r['worst_pct'] for r in p),default=''),
                           max_worst_pct_strict=max((r['finish_worst_pct'] for r in st),default='')))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-only',action='store_true')
    args=ap.parse_args()
    records=[];checks=[]
    for d in (('results',) if args.base_only else ('results','fine')):
        data,status=audit(d)
        records+=data;checks.append(status)
    save(D/'by_case.csv',records)
    save(D/'summary.csv',summarize(records))
    save(D/'paired.csv',paired(records))
    save(D/'overall.csv',overall(records))
    (D/'audit.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
