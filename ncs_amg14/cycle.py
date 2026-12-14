"""Fine-grid matrix-free Schur SA-AMG with explicit, coupled Galerkin coarse operators."""
from pathlib import Path
from functools import lru_cache
import copy, tempfile, subprocess, ctypes as ct
import torch
import numpy as np
import scipy.sparse as sp
from build import st, read

@lru_cache(None)
def compile_move():
    arch=''.join(map(str,torch.cuda.get_device_capability()))
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'transfer.so'
        subprocess.run(['nvcc','-arch=sm_'+arch,'-O3','--shared','-Xcompiler','-fPIC',
            str(Path(__file__).with_name('transfer.cu')),'-o',str(lib)],check=True)
        fn=ct.CDLL(str(lib)).apply_csr
    fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*6
    fn.restype=ct.c_int
    return fn

class Transfer:
    def __init__(self,P,mask):
        self.f=compile_move()
        self.n=mask.size
        self.m=P.shape[1]
        assert P.nnz<2**31 and P.shape[0]==mask.sum()
        # Expand only row lengths. Constrained nodes have no active neighbors.
        ptr=np.zeros(self.n+1,np.int32)
        ptr[1:][mask]=np.diff(P.indptr)
        np.cumsum(ptr,dtype=np.int32,out=ptr)
        assert int(ptr[-1])==P.nnz
        self.arrays=[st.gpu(x) for x in (ptr,P.indices.astype(np.int32,copy=False),
                                         P.data.astype(np.float32))]
        self.args=[a.data_ptr() for a in self.arrays]
    def apply(self,src,dst,down):
        assert src.dtype==dst.dtype==torch.complex64 and src.is_contiguous() and dst.is_contiguous()
        assert (src.numel(),dst.numel())==((self.n,self.m) if down else (self.m,self.n))
        code=self.f(int(down),self.n,*self.args,src.data_ptr(),dst.data_ptr(),
                    torch.cuda.current_stream().cuda_stream)
        if code:raise RuntimeError(f'transfer kernel: {code}')

def coarse_prolongations(d,fields,dims):
    k=1
    while sum(dims)>400:
        parts=[]
        for i,n in zip(fields,dims):
            path=d/f'P{i}_{k}.npz'
            parts.append(read(path) if path.exists() else sp.eye(n,format='csr'))
        newdims=[p.shape[1] for p in parts]
        if sum(newdims)>=sum(dims): raise ArithmeticError(('coarsening',k,dims))
        yield sp.block_diag(parts,format='csr') if len(parts)>1 else parts[0]
        dims=newdims
        k+=1

def galerkin(d,fields):
    if len(fields)==1:return read(d/'C33.npz')
    mats=[[None]*3 for _ in range(3)]
    for i in fields:
        for j in fields:
            if j>=i:
                a=read(d/f'C{i}{j}.npz')
                mats[i][j]=a
                if i!=j:mats[j][i]=a.T.tocsr()
    return sp.bmat(mats,format='csr')

def power(g,d,fields,sl,pressure):
    """Original seed, 16 real power steps on normalized H. Hq = Re(Sfs)+Im(Sfs)."""
    diag=torch.ones(g.shape,device='cuda',dtype=torch.float64)
    v=torch.zeros_like(diag)
    rng=np.random.default_rng(20261212)
    for i in fields:
        a=np.load(d/f'd{i}.npy')
        if not np.all(a>0):raise ArithmeticError('nonpositive diagonal')
        diag[i][g.mask[i]]=st.gpu(a)
        v[i][g.mask[i]]=st.gpu(rng.normal(size=len(a)))
    factor=diag[sl].reciprocal().to(torch.float32)
    root=diag.rsqrt_()
    v.div_(v.norm())
    for _ in range(16):
        z=g((v*root).to(torch.complex128))
        w=z[sl].real
        if pressure:w.add_(z[sl].imag)
        v[sl].copy_(w).mul_(root[sl])
        del w,z
        rho=v[sl].norm()
        v[sl].div_(rho)
    cap=(.95 if pressure else 1.85)/(1.15*float(rho))
    factor.mul_(min(.6 if pressure else .4,cap))
    if pressure:factor=factor.to(torch.complex64).mul_(1-1j)
    return factor,cap

class FineCycle:
    def __init__(self,g,d,pressure):
        self.g=g
        self.pressure=pressure
        fields=self.fields=[3] if pressure else [0,1,2]
        self.sl=slice(3,4) if pressure else slice(0,3)
        self.factor,cap=power(g,d,fields,self.sl,pressure)
        self.transfer=[Transfer(read(d/f'P{i}_0.npz'),g.info[st.ex.sc.FREE[i]].ravel()) for i in fields]
        self.dims=[p.m for p in self.transfer]
        a=galerkin(d,fields)
        assert a.shape==(sum(self.dims),)*2
        self.coarse,levels=st.ex.mg._hierarchy(a,coarse_prolongations(d,fields,self.dims),g.mask.device)
        self.stats=dict(cap=cap,coarse=levels,first_widths=self.dims)
        print('hierarchy',fields,self.stats,flush=True)
    def apply(self,b):
        # Keep all fine vectors in physical grid order. Other fields are identically zero.
        g,sl=self.g,self.sl
        x=torch.zeros(g.shape,device='cuda',dtype=b.dtype)
        x[sl]=self.factor*b
        for _ in range(2):
            x[sl].addcmul_(self.factor,b-g(x)[sl])
        r=b-g(x)[sl]
        coarse=torch.zeros(sum(self.dims),device=b.device,dtype=b.dtype)
        for p,u,v in zip(self.transfer,r,coarse.split(self.dims)):
            p.apply(u,v,True)
        corr=self.coarse(coarse,3,.6 if self.pressure else .4)
        for p,u,v in zip(self.transfer,corr.split(self.dims),r):
            p.apply(u,v,False)
        x[sl].add_(r)
        del r,coarse,corr
        for _ in range(3):
            x[sl].addcmul_(self.factor,b-g(x)[sl])
        return x

class MatrixFreeAMG:
    def __init__(self,g,d):
        self.g=g
        nu=g.cfg.poisson
        beta=(1-2*nu)/(2*(1-nu))
        gs=copy.copy(g)
        gs.args=(*g.args[:-2],g.args[-2]+beta*g.args[-1],g.args[-1])
        gs.count=[0,0]
        self.u=FineCycle(g,d,False)
        self.q=FineCycle(gs,d,True)
        self.stats=dict(u=self.u.stats,q=self.q.stats)
    def apply(self,r):
        z=self.u.apply(r[:3])
        b=r[3:]-self.g(z)[3:]
        z[3:].copy_(self.q.apply(b)[3:])
        return z
    def step(self,v):
        original=v.device
        g=self.g
        z=self.apply(v.to(g.mask.device)*g.W)
        w=g(z).div_(g.W)
        return z.to(original),w.to(original)

