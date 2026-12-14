"""Scalar CPU port of the branch-recovery experiment, not the trained Biot net.
A shared polynomial graph filter is fitted once on unit-interval operators.
No coordinates or observations enter the filter. All matrices use the same weights.
"""
from pathlib import Path
import time, os, sys, json, csv
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigvalsh_tridiagonal
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu
from numba import njit
import hashlib
D=Path(__file__).resolve().parent
# Reuse just the two NumPy routines, avoiding a second OpenMP runtime from CUDA/PyTorch.
import ast
_p=D.parents[1]/'ncs_lbr/recovery.py'
_ast=ast.parse(_p.read_text(encoding='utf8'))
_ast.body=[f for f in _ast.body if isinstance(f,ast.FunctionDef) and f.name in ('minimax','acceptable')]
assert len(_ast.body)==2
exec(compile(_ast,str(_p),'exec'))
norm=np.linalg.norm
clock=time.perf_counter

def train():
    # Fit the shared degree-two residual filter. Only high graph frequencies
    # are optimized; coarse Galerkin solves address smooth errors.
    gen=np.random.default_rng(12062026)
    x=(np.arange(50)+.5)/50
    chol=np.linalg.cholesky(np.exp(-.5*((x[:,None]-x)/.3)**2)+1.e-11*np.eye(50))
    K=1+(gen.standard_normal((256,50)) @ chol.T)**2
    eig=[]
    for k in K:
        d=k[1:]+k[:-1]
        eig.extend(eigvalsh_tridiagonal(np.ones(49),-k[1:-1]/np.sqrt(d[:-1]*d[1:])))
    z=np.array(eig);z=z[z>=.32]
    # Two identical loop passes. Minimize the residual norm after both.
    def cost(t):return (1-z*(t[0]+z*(t[1]+z*t[2])))**2
    coeff=least_squares(cost,[1.,-.2,0.],gtol=1.e-11,ftol=1.e-12).x
    lam=np.linspace(1.e-7,2.,5000)
    assert np.max(abs(1-lam*np.polynomial.polynomial.polyval(lam,coeff)))<1.
    return coeff

@njit
def aggregates(ii,jj,xx):
    # Greedy aggregates built directly on the stencil; no geometry-specific grids.
    n=len(ii)-1
    groups=np.full(n,-1,np.int32);m=0
    for i in range(n):
        if groups[i]>=0:continue
        peak=0.
        for a in range(ii[i],ii[i+1]):
            if jj[a]!=i:peak=max(peak,-xx[a])
        for a in range(ii[i],ii[i+1]):
            j=jj[a]
            if i!=j and groups[j]<0 and -xx[a]>.22*peak:groups[j]=m
        if groups[i]==-1:
            # If none is open, attach to strongest assigned neighbour.
            assigned=False
            for a in range(ii[i],ii[i+1]):
                if groups[jj[a]]==m:assigned=True
            if not assigned and peak>0:
                for a in range(ii[i],ii[i+1]):
                    if -xx[a]==peak and groups[jj[a]]>=0:
                        groups[i]=groups[jj[a]];break
        if groups[i]<0:
            groups[i]=m;m+=1
    return groups,m

class Hierarchy:
    def __init__(self,A,theta):
        self.t=theta
        self.A=A.tocsr()
        self.shape=[len(A.indptr)-1]
        d=self.A.diagonal()
        assert np.all(d>0)
        self.di=1./d
        rho=np.max(np.asarray(abs(self.A).sum(axis=1)).ravel()*self.di)
        self.scale=np.minimum(1.,2./rho)*self.di
        n=A.shape[0]
        if n<=48:
            self.direct=splu(A.tocsc())
            return
        labels,m=aggregates(self.A.indptr,self.A.indices,self.A.data)
        assert 0<m<n
        raw=sp.csr_matrix((np.ones(n),labels,np.arange(n+1,dtype=np.int32)),shape=(n,m))
        P=(raw-sp.diags(.66*self.scale)@(self.A@raw)).tocsr()
        # Truncate small weights, retain row sums.
        sums=np.asarray(P.sum(axis=1)).ravel()
        P.data[abs(P.data)<.015]=0
        P.eliminate_zeros()
        sums2=np.asarray(P.sum(axis=1)).ravel()
        self.P=(sp.diags(np.divide(sums,sums2,out=np.ones_like(sums),where=abs(sums2)>1e-10))@P).tocsr()
        self.R=self.P.T.tocsr()
        B=(self.R@(self.A@self.P)).tocsr()
        self.child=Hierarchy(((B+B.T)*.5).tocsr(),theta)
        self.shape+=self.child.shape
    def filt(self,r):
        v=self.scale*r
        if self.t is None: # conventional control, same number of stencil products
            z=.66*v
            for i in range(2):z+=.66*(v-self.scale*(self.A@z))
            return z
        t0,t1,t2=self.t
        w=self.scale*(self.A@v)
        return t0*v+t1*w+t2*self.scale*(self.A@w)
    def apply(self,r):
        if hasattr(self,'direct'):return self.direct.solve(r)
        z=self.filt(r)
        z+=self.P@self.child.apply(self.R@(r-self.A@z))
        z+=self.filt(r-self.A@z)
        return z
    def branch(self,r):
        u=self.di*r
        return u+.18*self.di*(r-self.A@u)

def blocks(h,mask):
    return np.array([norm(h[mask]),norm(h[~mask])])

def recover(pc,h,V,Z,H,mask,tol):
    # Original real counterpart of Recovery.directions. Fine branch J
    # is symmetric, so (A J)^T h = J A h. The two objectives now concern
    # two spatial regions rather than displacement and pressure.
    A=pc.A
    pinv=np.linalg.pinv(H,rcond=1e-10)
    v=V[:-1].T@(V[:-1]@pc.branch(A@h))
    u=pc.branch(v);ell=A@u
    p=pinv@(V@ell)
    cols=[]
    e=ell-V.T@(H@p)
    if norm(e)>1.e-5*norm(ell):cols.append((e,u-Z.T@p))
    q=pinv@(V@(h*mask))
    k=V.T@(H@q)
    if norm(k)>1.e-6*norm(h):cols.append((k,Z.T@q))
    if not cols:return
    Q=np.column_stack([c[0] for c in cols]+[h])
    scales=np.linalg.norm(Q,axis=0);scales[-1]=1.
    if not np.all(scales>0):return
    Q/=scales
    G=np.stack([Q[m].T@Q[m] for m in (mask,~mask)])
    c,info=minimax(G,blocks(h,mask),tol)
    if info['obj']>=1-1.e-7 or info['gap']>1.e-6:return
    return sum(y*col[1] for y,col in zip(c/scales[:-1],cols))

def solve(pc,b,mask,use=True,x0=None,tol=1e-8,restart=4,cap=256):
    A=pc.A;n=len(b);scale=norm(b) or 1.
    rhs=b/scale
    x=np.zeros(n) if x0 is None else x0.copy()/scale
    h=rhs-A@x;steps=tries=accepted=0
    trace=[norm(h)]
    t=clock()
    while norm(h)>tol and steps<cap:
        m=min(restart,cap-steps)
        V=np.empty((m+1,n));Z=np.empty((m,n));H=np.zeros((m+1,m))
        beta=norm(h)
        V[0]=h/beta
        for j in range(m):
            Z[j]=pc.apply(V[j])
            w=A@Z[j]
            for _ in range(2):
                proj=V[:j+1]@w
                H[:j+1,j]+=proj
                w-=V[:j+1].T@proj
            hn=norm(w)
            H[j+1,j]=hn
            V[j+1]=w/max(1.e-28,hn)
            f=np.zeros(j+2);f[0]=beta
            hess=H[:j+2,:j+1]
            y=np.linalg.lstsq(hess,f,rcond=1.e-13)[0]
            steps+=1
            if norm(f-hess@y)<tol or hn<1.e-20:break
        x+=Z[:j+1].T@y
        h=rhs-A@x
        if use and norm(h)>tol and j+1==m:
            tries+=1
            dx=recover(pc,h,V,Z,H,mask,tol)
            if dx is not None:
                hh=rhs-A@(x+dx)
                if acceptable(blocks(h,mask),blocks(hh,mask),tol) and norm(hh)<norm(h):
                    x+=dx;h=hh;accepted+=1
        trace.append(norm(h))
    x*=scale
    residual=norm(b-A@x)/scale
    return x,dict(iters=steps,attempts=tries,accepted=accepted,solve_s=clock()-t,residual=residual,
                  passed=bool(residual<=tol*(1+1.e-5)),initial=trace[0])

def line(k):
    return sp.diags([-(k[1:-1]),k[1:]+k[:-1],-(k[1:-1])],[-1,0,1],format='csr')
def start():
    t=clock();theta=train()
    out=D/'scalar_outputs';out.mkdir(exist_ok=True)
    f=out/'coefficients.json'
    info=dict(seed=12062026,rho_basis='normalized D^-1 A',samples=256,n_cells=50,theta=list(theta))
    if not f.exists():f.write_text(json.dumps(dict(**info,fit_seconds=clock()-t),indent=2))
    saved=json.loads(f.read_text())
    np.testing.assert_allclose(saved['theta'],theta,rtol=1.e-4,atol=1.e-7)
    aggregates(np.array([0,1],np.int32),np.array([0],np.int32),np.array([1.]))
    return out,np.array(saved['theta'])
if __name__=='__main__':
    out,t=start()
    print(t)
    for name in sys.argv[1:]:
        path=D/(('heat' if name.startswith('fig') else name.split('_')[0])+'_outputs')
        a=sp.load_npz(path/(name+'_A.npz'));d=np.load(path/(name+'_fields.npz'))
        t0=clock();pc=Hierarchy(a,t)
        print(name,pc.shape,clock()-t0,flush=True)
        x,m=solve(pc,d['b'],d['mask'])
        print(name,m,'error',norm(x-d['ref'])/norm(d['ref']),flush=True)
