"""Measure Q1 fields and gradients on the finest reference grid without resampling its fine solution."""
from inputs import *
import csv
def prolongate(a):
    while len(a)<321:
        b=np.empty((len(a)*2-1,)*2)
        b[::2,::2]=a
        b[1::2,::2]=(a[:-1]+a[1:])*.5
        b[:,1::2]=(b[:,:-1:2]+b[:,2::2])*.5
        a=b
    return a
def cell(u):
    return np.stack((u[:-1,:-1],u[:-1,1:],u[1:,1:],u[1:,:-1]),axis=-1).reshape(-1,4)
def evaluate(u,ref):
    A,B=cell(prolongate(u)),cell(ref)
    M=np.array([[4,2,1,2],[2,4,2,1],[1,2,4,2],[2,1,2,4]])/36
    H=np.array([[4,-1,-2,-1],[-1,4,-1,-2],[-2,-1,4,-1],[-1,-2,-1,4]])/6
    def pct(W):
        norm=lambda X:np.einsum('ni,ij,nj->',X,W,X)
        return 100*np.sqrt(norm(A-B)/norm(B))
    return dict(L2_to_320_pct=pct(M),grad_to_320_pct=pct(H),max_abs_to_320=float(np.max(abs(A-B))))
if __name__=='__main__':
    rows=[]
    for panel in ('b','c','d','d_flux','e'):
        mesh=load('d_flux_mesh' if panel=='d_flux' else panel+'_display_mesh')
        ref=mesh['u320']
        for n in (40,80,160):
            rows.append(dict(panel=panel,mode='Q1',n=n,**evaluate(mesh['u'+str(n)],ref)))
        for kind in ('public','weights','centered'):
            u=np.load(here/'fields'/f'{kind}_{panel}.npz')['pressure'].reshape(41,41)
            rows.append(dict(panel=panel,mode=kind,n=40,**evaluate(u,ref)))
    with (here/'continuous.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (here/'refinement.csv').open() as f: 
        for r in csv.DictReader(f):
            if r['n']!='320' or r['material']=='code':continue
            key='d_flux' if r['material']=='flux' else r['panel']
            a=next(r for r in rows if r['panel']==key and r['mode']=='Q1' and r['n']==160)
            np.testing.assert_allclose(a['L2_to_320_pct'],float(r['prev_L2_pct']),rtol=1.e-8)
            np.testing.assert_allclose(a['grad_to_320_pct'],float(r['prev_grad_pct']),rtol=1.e-8)
    print('Integrated pressure and gradient changes independently checked for five cases.')
