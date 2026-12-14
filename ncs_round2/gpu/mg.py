"""Galerkin multigrid for the fixed-stress triangular preconditioner.

All hierarchy decisions and inverses are made on the CPU before capture.
Only fixed-shape Torch operations run in a V cycle.
"""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import torch


def _csr(A):
    A = sp.csr_matrix(A,copy=False)
    A.sum_duplicates()
    A.sort_indices()
    return A


def _upload(A,device):
    A = _csr(A)
    def move(x,dtype):
        return torch.as_tensor(x.astype(dtype,copy=False),device=device)
    return torch.sparse_csr_tensor(move(A.indptr,np.int32),move(A.indices,np.int32),
        move(A.data,np.complex64),size=A.shape,dtype=torch.complex64,device=device,
        check_invariants=False)


def _amg(A,sizes):
    """Independent scalar SA interpolation, full coupled Galerkin operator."""
    import pyamg
    paths = []
    offsets = np.cumsum([0]+list(sizes))
    for start,end in zip(offsets[:-1],offsets[1:]):
        block = A[start:end,start:end]
        if np.iscomplexobj(block.data):
            block = block.real + block.imag
        block = _csr(block)
        block.eliminate_zeros()
        # Local row-sum scaling avoids random spectral-radius estimates.
        ml = pyamg.smoothed_aggregation_solver(block,symmetry="symmetric",
            strength=("symmetric",{"theta":0.02}),aggregate="standard",
            smooth=("jacobi",{"weighting":"local","omega":1.15}),
            improve_candidates=None,presmoother=None,postsmoother=None,
            max_coarse=384//len(sizes),max_levels=12)
        paths.append([_csr(level.P) for level in ml.levels[:-1]])
        del ml
    dims = list(sizes)
    for level in range(max(map(len,paths),default=0)):
        parts = [path[level] if level<len(path) else sp.eye(n,format="csr")
                 for n,path in zip(dims,paths)]
        dims = [p.shape[1] for p in parts]
        yield _csr(sp.block_diag(parts,format="csr")) if len(parts)>1 else parts[0]
        if sum(dims)<=400:
            return


def _axis(x):
    # Nested nodes include both physical endpoints. Retain an interior node
    # in narrow axes so that two constrained walls do not remove an entire field.
    n = len(x)
    nc = min(n,max(3,n//2+1))
    picks = np.rint(np.linspace(0,n-1,nc)).astype(np.int32)
    y = x[picks]
    right = np.searchsorted(y,x).clip(1,nc-1)
    t = (x-y[right-1])/(y[right]-y[right-1])
    P = sp.csr_matrix((np.stack((1-t,t),1).ravel(),
                       np.stack((right-1,right),1).ravel(),
                       np.arange(0,2*n+1,2)),shape=(n,nc))
    P.eliminate_zeros()
    return y,picks,P


def _gmg(coords,masks):
    while sum(int(f.sum()) for f in masks)>400:
        new,indices,axis_p = zip(*(_axis(x) for x in coords))
        idx = np.ix_(*indices)
        coarse = [f[idx] for f in masks]
        T = sp.kron(axis_p[0],sp.kron(axis_p[1],axis_p[2],format="csr"),format="csr")
        parts = [T[f.ravel()][:,c.ravel()] for f,c in zip(masks,coarse)]
        yield _csr(sp.block_diag(parts,format="csr")) if len(parts)>1 else parts[0]
        masks,coords = coarse,new


def _hierarchy(A,prolongations,device):
    """Use diagonal Jacobi for elasticity, sector-scaled Jacobi for pressure."""
    A = _csr(A)
    levels = []
    summary = []
    for P in prolongations:
        if A.shape[0]<=400:
            break
        if P.shape[0]!=A.shape[0] or P.shape[1]>=P.shape[0] or P.shape[1]==0:
            raise ValueError(f"Invalid interpolation shape {P.shape} for {A.shape}")
        R = P.T.tocsr()
        if np.iscomplexobj(A.data):
            # (1-i)S has Hermitian part H=Re S+Im S and skew part bounded
            # by H in energy. omega < 1/rho(D^-1 H) suffices for contraction.
            H = A.real+A.imag
            phase,safety = 1-1j,.95
        else:
            H = A
            phase,safety = 1.,1.85
        d = H.diagonal()
        if np.any(d<=0):
            raise ValueError("Nonpositive diagonal in coarse operator")
        # The raw row-sum bound is overly conservative at small cut cells.
        # Use a deterministic power estimate with a 15 percent margin.
        root = 1/np.sqrt(d)
        v = np.random.default_rng(20261212).normal(size=len(d))
        v /= np.linalg.norm(v)
        for _ in range(16):
            v = root*(H@(root*v))
            rho = np.linalg.norm(v)
            v /= rho
        cap = float(safety/(1.15*rho))
        inv = torch.as_tensor(phase/d,dtype=torch.complex64,device=device)
        levels.append((_upload(A,device),_upload(P,device),_upload(R,device),inv,cap))
        summary.append((A.shape[0],A.nnz,cap))
        del H
        A = _csr(R@(A@P))
    if A.shape[0]>400:
        raise RuntimeError(f"Grid did not coarsen below 400 unknowns: {A.shape}")
    summary.append((A.shape[0],A.nnz,None))
    coarse = torch.as_tensor(la.inv(A.toarray()).copy(order="C"),
                             dtype=torch.complex64,device=device)

    def cycle(rhs,nu,omega,depth=0):
        if depth==len(levels):
            return torch.mv(coarse,rhs)
        mat,P,R,inv,cap = levels[depth]
        factor = min(omega,cap)*inv
        # First presmoothing step starts at zero. Reuse its residual for restriction.
        x = factor*rhs if nu else torch.zeros_like(rhs)
        r = rhs-torch.mv(mat,x) if nu else rhs
        for _ in range(1,nu):
            x = x+factor*r
            r = rhs-torch.mv(mat,x)
        correction = cycle(torch.mv(R,r),nu,omega,depth+1)
        x = x+torch.mv(P,correction)
        for _ in range(nu):
            x = x+factor*(rhs-torch.mv(mat,x))
        return x
    return cycle,summary


def build(m,b,blocks,method):
    """Return pc(r, nu, wu, wq) for compact free [u,v,w,q] CUDA residuals."""
    if method not in ("amg","gmg"):
        raise ValueError(method)
    Kuu,Kqu,S_fs,_,_ = blocks
    device = b["u_free"].device
    masks = [b[k][0].detach().cpu().numpy().astype(bool,copy=False)
             for k in ("u_free","v_free","w_free","flu_free")]
    # Normalised physical coordinates differ from metres by a constant on
    # each axis. Linear interpolation fractions are unchanged by this scaling.
    grid = m.coord_grid
    coords = tuple(x.detach().cpu().numpy().astype(np.float64)
                   for x in (grid[2,:,0,0],grid[1,0,:,0],grid[0,0,0,:]))
    def make(A,free):
        sizes = [int(f.sum()) for f in free]
        assert sum(sizes)==A.shape[0]
        operators = _amg(A,sizes) if method=="amg" else _gmg(coords,free)
        return _hierarchy(A,operators,device)
    ucycle,ulevels = make(Kuu,masks[:3])
    qcycle,qlevels = make(S_fs,masks[3:])
    coupling = _upload(Kqu,device)
    n = Kuu.shape[0]
    def pc(r,nu,wu,wq):
        zu = ucycle(r[:n],nu,wu)
        zq = qcycle(r[n:]-torch.mv(coupling,zu),nu,wq)
        return torch.cat((zu,zq))
    pc.levels = {"u":ulevels,"q":qlevels}
    return pc
