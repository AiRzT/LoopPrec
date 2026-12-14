"""Join raw arrays, journal data, COMSOL exports and iteration logs. No fitting here."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import csv,json,re,sys
import numpy as np
import scipy.sparse as sp
from scipy.linalg import norm
root=Path(__file__).resolve().parent
base=root.parent/'ncs_paper_compare/noem'
dest=root/'recomputed'
dest.mkdir(exist_ok=True)
L=root/'loop'
N=root/'native'
H=root/'heat'
S=H/'systems'
J=root/'darcy'
def read(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (dest/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def rel(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return 100*norm(a-b)/norm(b)
def reduced(rows,method):return [r for r in rows if r['method']==method]
def nums(rows,k):return np.array([float(r[k]) for r in rows])
def mesh():
    summary=[];details=[]
    for src in sorted(N.glob('*/convergence.csv')):
        name=src.parent.name
        if name.removesuffix('_graded') not in ('fig4b','fig4c','fig5b','flow_b','flow_e','heat_100'): continue
        raw=read(src)
        logs=(src.parent/'progress.log').read_text(encoding='utf8',errors='replace')
        dof=re.findall(r'(?:求解的自由度数[：:]|Number of degrees of freedom solved for:\s*)(\d+)',logs)
        assert len(raw)==len(dof)
        for i,z in enumerate(raw):
            tag=z['case'] if name=='lines' else name
            details.append(dict(case=tag,level=z.get('level',i%6),dof=int(dof[i]),elements=z.get('ntri',z.get('elements')),hmax=z.get('h',''),field_change_pct=z['delta_field_pct'],gradient_change_pct=z['delta_grad_pct'],energy_change_pct=z.get('delta_energy_pct','')))
            if name=='lines' and (i+1)%6 or name!='lines' and i<len(raw)-1:continue
            summary.append(dict(**details[-1],field_0p1=int(float(z['delta_field_pct'])<.1),gradient_1=int(float(z['delta_grad_pct'])<1)))
    save('comsol_all.csv',details);save('comsol_last.csv',summary)
    print('COMSOL',len(details),'levels',len(summary),'sequences')
    return summary
def compare(summary):
    rows=[]
    for info in summary:
        tag=info['case'];case=tag.removesuffix('_graded')
        def add(method,y,ok=True):
            rows.append(dict(case=tag,dof_reference=info['dof'],method=method,samples=ref.size,solver_pass=int(ok),rel_pct=rel(y,ref),max_abs=float(np.max(abs(y-ref))),field_0p1=info['field_0p1'],gradient_1=info['gradient_1']))
        if case.startswith('flow'):
            k=case.split('_',1)[1]
            ref=np.load(N/tag/'values.npz')['level3'][0,-1681:]
            d=np.load(J/'systems'/(k+'.npz'))
            u=np.load(L/('6'+k+'.npz'))
            def whole(z):
                v=d['boundary'].copy();v[d['free']]=z;return v
            for mode in ['public','weights','centered']:
                f=np.load(J/'fields'/(mode+'_'+k+'.npz'))
                add('NOEM_'+mode,f['pressure'],f['trace'][-1]<.001)
            if not k.startswith('d'):add('journal_FEM',d['author'][:,2])
            fine=np.load(J/'systems'/('d_flux_mesh.npz' if k=='d_flux' else k+'_display_mesh.npz'))['u320'][::8,::8].ravel()
            add('Q1_320',fine)
        elif case.startswith(('fig','heat')):
            native=np.load(N/tag/'values.npz')
            ref=native['level3'][0]
            u=np.load(L/(case+'.npz'))
            if case.startswith('fig'):
                def whole(z):return z
                f=np.load(S/(case+'_xlsx_trace_100.npz'))
                np.testing.assert_allclose(f['pts'],native['points'])
                add('journal_FEM',f['pub_FEM'])
                add('journal_NOEM',f['pub_NOEM'])
                add('NOEM_public',f['full'])
                fine=4 if case=='fig5b' else 8
                add('P1_refined',np.load(S/f'{case}_refine{fine}.npz')['field'])
            else:
                d=dict(np.load(S/(case+'_fields.npz')))
                P=sp.load_npz(S/(case+'_P.npz'))
                def whole(z):
                    field=np.empty(len(d['xy']));field[d['free']]=z;field[d['fixed']]=d['bc']
                    return P@field
                f=np.load(S/(case+'_grid.npz'))
                np.testing.assert_allclose(f['points'],native['points'])
                add('NOEM_public',f['noem'])
            add('NOEM_HC_new',np.load(S/(case+'_hc.npz'))['grid'])
        for m in ('lu','jacobi','loop','loop_lbr'):add(m,whole(u[m]))
    save('vs_comsol.csv',rows)
    for z in rows:
        if z['method'] in ['NOEM_public','NOEM_HC_new','NOEM_weights','loop_lbr','NOEM_public_HC','NOEM_public_10_corrected']:print(z['case'],z['method'],round(z['rel_pct'],6),z['solver_pass'])

if __name__ == '__main__':
    compare(mesh())
