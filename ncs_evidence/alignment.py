"""Nested residual projections, diagnostic only. No training, no line-search on solution error."""
import sys,os,csv
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
D=Path(__file__).resolve().parent
import numpy as np
from numpy.linalg import norm
from scipy.sparse.linalg import splu

def states():
    if sys.argv[1]=='biot':
        sys.path.insert(0,str(D/'mechanism'))
        import core as b
        with b.torch.inference_mode():
            models=b.Models()
            for name in b.IDS:
                p=b.Problem(models,name)
                yield 'biot','40x12x20',name,p.A,p.dc,p.f,p.x0,p.W,p.ref,[slice(0,p.nu),slice(p.nu,None)],lambda r:p.correct(r,'full')
    elif sys.argv[1]=='transfer':
        sys.path.insert(0,str(D/'transfer'))
        import transfer as t
        with t.torch.inference_mode():
            net=t.load_network()
            for dims in [(12,8,8),(16,12,12)]:
                mesh=t.Q1(dims)
                for kind in t.PHYSICS:
                    for mat in t.MATERIALS:
                        s=t.System(mesh,kind,mat)
                        corr=t.Projection(s,net)
                        truth=splu(s.A.tocsc())
                        for load in t.LOADS:
                            f=s.rhs(load)
                            yield kind,'x'.join(map(str,dims)),mat+'_'+load,s.A,s.diag,f,np.zeros_like(f),s.scales(f),truth.solve(f),s.blocks,lambda r:corr(r/s.diag)
    else:raise ValueError('use biot or transfer')

def project(A,r,w,zlist):
    # Explicit orthonormalization of the residual images, updating directions in tandem.
    y=r/w
    U=[];Z=[];shares=[]
    for z in zlist:
        z=z.astype(y.dtype)
        d=(A@z)/w
        dn=norm(d)
        for _ in range(2):
            for u,v in zip(U,Z):
                h=np.vdot(u,d)
                d-=h*u
                z-=h*v
        if norm(d)<=1.e-12*dn:continue
        shares.append((norm(d)/dn)**2)
        Z.append(z/norm(d));U.append(d/norm(d))
    coeff=np.asarray(U).conj()@y
    dx=coeff@np.asarray(Z)
    resid=r-A@dx
    eta=(norm(resid/w)/norm(y))**2
    assert abs(1-eta-(norm(coeff)/norm(y))**2)<1.e-9
    return dx,resid,eta,shares[-1]

def rows():
    for kind,mesh,name,A,diag,f,x0,w,ref,blocks,net in states():
        x=x0.copy()
        for k in range(25):
            r=f-A@x
            if k in (0,1,9,24):
                j=r/diag
                r1=project(A,r,w,[j])[1]
                j2=r1/diag
                n=net(r1)
                r2=project(A,r,w,[j,j2])[1]
                j3=r2/diag
                results={}
                for tag,space in [('J',[j]),('JJ',[j,j2]),('JN',[j,n]),('JJJ',[j,j2,j3]),('JJN',[j,j2,n])]:
                    dx,rr,ratio,new=project(A,r,w,space)
                    results[tag]=ratio
                    er=[norm((ref-x-dx)[sl])/norm((ref-x)[sl]) for sl in blocks]
                    red=[norm(rr[sl])/norm(r[sl]) for sl in blocks]
                    yield dict(kind=kind,grid=mesh,case=name,sweeps=k,trial=tag,
                               residual_sq_ratio=ratio,novel_image_sq=new,
                               max_field_ratio=max(er),max_block_ratio=max(red),
                               all_drop=max(er+red)<1,delta_vs_jj=1-ratio/results.get('JJ',ratio))
                assert results['JJN']<=results['JJ']+1.e-10 and results['JN']<=results['J']+1.e-10
            x+=.3*r/diag

if __name__=='__main__':
    targets=list(rows())
    with (D/('alignment_'+sys.argv[1]+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=targets[0])
        writer.writeheader()
        writer.writerows(targets)
    print(len(targets),'rows. All orthogonal projection and nested space tests passed.')
