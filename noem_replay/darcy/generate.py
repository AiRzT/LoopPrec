"""Reconstruct 2-D local operator datasets from specified distributions. No test-panel responses used."""
from inputs import *
import darcy_bench as db
from scipy.linalg import solveh_banded
from scipy.spatial.distance import cdist
from time import perf_counter
from hashlib import sha256
R=20
Q=21
Ntrain,Nval,Ntest=5000,500,500
seed=20261214
Ntot=Ntrain+Nval+Ntest
nlocal=np.arange(Q*Q).reshape(Q,Q)
interface=(np.rint((db.xy[db.inter]-.5)*R).astype(int) @ np.array([1,Q]))
inside=nlocal[1:-1,1:-1].ravel()
xy=(np.array(np.meshgrid(*([np.linspace(0,1,Q)]*2))).reshape(2,-1)).T
np.testing.assert_allclose(xy[interface],db.xy[db.inter]-.5,atol=1.e-12)
np.testing.assert_allclose(xy[inside],db.xy[db.core]-.5,atol=1.e-12)
elem=nlocal[:-1,:-1].ravel()[:,None]+np.array([0,1,Q+1,Q])
st=db.stencil.sum(0)
coords=xy[elem].mean(1)
np.testing.assert_allclose(coords,db.cen[db.central]-.5,atol=1.e-12)

def chol(x):
    D=cdist(x,x,'sqeuclidean')
    return np.linalg.cholesky(np.exp(-.5*D/.3**2)+np.eye(len(x))*1.e-10)
def geometry(p):
    x,y=(coords-.5).T
    a,b,t=p.T[:,:,None]
    return np.where(((np.cos(t)*x+np.sin(t)*y)/a)**2+((np.cos(t)*y-np.sin(t)*x)/b)**2<=1.+1.e-12,1000.,1.)

toin=np.full(Q*Q,-1)
toin[inside]=np.arange(len(inside))
rows,cols=[v.ravel() for v in (np.repeat(elem,4,axis=1),np.tile(elem,(1,4)))]
rid,cid=toin[rows],toin[cols]
Aidx=(rid>=cid)&(cid>=0)
Bidx=(rid>=0)&(cid<0)
aind=(rid[Aidx]-cid[Aidx])*361+cid[Aidx]
bind=rid[Bidx]
def solve(k,t):
    # Exact Dirichlet elimination in the local 21x21 Q1 system, LAPACK DPBSV.
    p=np.zeros(Q*Q)
    p[interface]=t
    v=(k[:,None]*st.ravel()).ravel()
    a=np.bincount(aind,v[Aidx],21*361).reshape(21,361)
    b=np.bincount(bind,-v[Bidx]*p[cols[Bidx]],361)
    p[inside]=solveh_banded(a,b,lower=True,check_finite=False)
    return p

def sample(key):
    rng=np.random.default_rng(seed+ord(key))
    t=rng.standard_normal((Ntot,80))@chol(xy[interface]).T
    if key=='e':
        t+=5.
        # Kirchhoff variable w=sgn(p) log(1+10 |p|) obeys Laplace's equation in the NOE.
        w=np.sign(t)*np.log1p(10*np.abs(t))
        H=np.stack([solve(np.ones(400),v) for v in np.eye(80)])
        W=w@H
        U=np.sign(W)*np.expm1(np.abs(W))*.1
        F=np.empty((Ntot,0))
    else:
        t-=t.mean(axis=1,keepdims=True)
        if key=='d':
            F=rng.uniform([.25,.08,0.],[.45,.23,np.pi],size=(Ntot,3))
            K=geometry(F)
        else:
            L=chol(coords[:20])
            g=(L@rng.standard_normal((Ntot,20,20))@L.T).reshape(Ntot,-1)
            K=F=np.exp(g) if key=='b' else np.where(g>0.,12.,3.)
        U=np.stack([solve(k,v) for k,v in zip(K,t)])
    assert np.max(abs(U[:,interface]-t))<1.e-10
    assert np.all(U.max(axis=1)<=t.max(axis=1)+1.e-10)
    assert np.all(U.min(axis=1)>=t.min(axis=1)-1.e-10)
    return dict(features=F.astype('f'),t=t.astype('f'),u=U.astype('f'),xy=xy.astype('f'))
def hashdata(z):
    h=sha256()
    for k,v in z.items():
        h.update(k.encode())
        h.update(v.tobytes())
    return h.hexdigest()
if __name__=='__main__':
    for key in 'cbde':
        start=perf_counter()
        z=sample(key)
        np.savez(here/(key+'_local.npz'),**z)
        print(key,hashdata(z),perf_counter()-start)

