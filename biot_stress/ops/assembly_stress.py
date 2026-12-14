"""CPU H8 assembly on the stretched tensor-product grid used by scale.build."""
import numpy as np
import scipy.sparse as sp


def assemble(m, b):
    """Return free CSR (Kuu, Kqu, S_fs, Kqq, Kuq) for one harmonic case.

    Scalar rows have at most 27 neighbours. Scatter each cell's 8 by 8
    contributions into that fixed stencil, avoiding particle-sized COO arrays.
    """
    def host(tensor, dtype=np.float64):
        return tensor.detach().cpu().numpy().astype(dtype, copy=False)

    n = m.n_nodes
    shape = (m.nz_n, m.ny_n, m.nx_n)
    cells = (shape[0]-1)*(shape[1]-1)*(shape[2]-1)
    if m.n_mp != 8*cells or b["vol_mp"].shape[0]!=1:
        raise ValueError("Expected a single case with 2x2x2 particles per cell")
    lam = float(m.lam)
    cp, ce = float(b["mp_num"].item()), float(b["me_num"].item())
    nu = m.cfg.poisson
    az = float(getattr(m.cfg, 'az', 1.0))
    if not np.isfinite(az) or az <= 0:
        raise ValueError('az must be finite and positive')
    beta = (1-2*nu)/(2*(1-nu))
    vol = host(b["vol_mp"]).reshape(cells,8)
    flow = vol * host(b["kr_mp"]).reshape(cells,8)
    masks = [host(b[k],bool).ravel() for k in ("u_free","v_free","w_free","flu_free")]
    conn = host(m.conn[::8],np.int32)
    # Local ordering bx + 2 by + 4 bz. Neighbour direction encoded in base 3.
    corner = np.array([0,1,3,4,9,10,12,13],np.int32)
    direction = (13 + corner[None,:]-corner[:,None])
    slot = (27*conn[:,:,None]+direction).reshape(-1).astype(np.intp)
    nslot = n*27

    # Use exact dyadic reference shape values. Each reference gradient's
    # first entry is -9/16; recover physical scales from each stretched cell.
    N = host(m.N[:8])
    nodes = np.arange(8)
    grads, scale = [],[]
    for i,g in enumerate((m.gx,m.gy,m.gz)):
        side = ((nodes>>i)&1)
        f = np.where(side[:,None]==side[None,:],.75,.25)
        grads.append((N/f)*(2*side-1)[None,:])
        scale.append(host(g[::8,0])/(-.5625))

    # All particles in ordinary cells have equal volume. Only cut cells need
    # the full eight-term volume sum. Conductivity is always evaluated per MP.
    cut = np.flatnonzero(np.ptp(vol,axis=1)>0)
    def integrate(left,right,factor=None,hydraulic=False):
        table = (left[:,:,None]*right[:,None,:]).reshape(8,64)
        if hydraulic:
            local = flow @ table
            local *= factor[:,None]
        else:
            w = vol[:,0] if factor is None else vol[:,0]*factor
            local = w[:,None]*table.sum(axis=0)
            if cut.size:
                tmp = vol[cut] @ table
                if factor is not None:
                    tmp *= factor[cut,None]
                local[cut] = tmp
        return np.bincount(slot,weights=local.ravel(),minlength=nslot)

    # For each trial component, map the 27 slots to compact free indices.
    columns = []
    for free in masks:
        ids = np.where(free,np.cumsum(free,dtype=np.int32)-1,-1).reshape(shape)
        padded = np.pad(ids,1,constant_values=-1)
        columns.append(np.lib.stride_tricks.sliding_window_view(
            padded,(3,3,3)).reshape(n,27))

    def restrict(data,i,j):
        col = columns[j]
        valid = (col>=0) & masks[i][:,None]
        count = valid.sum(axis=1,dtype=np.int32)[masks[i]]
        ptr = np.empty(count.size+1,dtype=np.int32)
        ptr[0] = 0
        np.cumsum(count,out=ptr[1:])
        return sp.csr_matrix((data.reshape(n,27)[valid],col[valid],ptr),
                             shape=(count.size,int(masks[j].sum())))

    # Trace term and exact-radius surface penalty are common to all diagonals.
    diag = [integrate(g,g,h*h) for g,h in zip(grads,scale)]
    trace = diag[0]+diag[1]+diag[2]
    pc = host(b["pen_conn"],np.int32).reshape(-1,8)
    if len(pc):
        pN = host(b["pen_N"]).reshape(-1,8)
        pw = host(b["pen_w"]).reshape(-1,1,1)
        np.add.at(trace,27*pc[:,:,None]+direction,pw*pN[:,:,None]*pN[:,None,:])
    blocks = [[None]*3 for _ in range(3)]
    for i in range(3):
        blocks[i][i] = restrict(trace+(lam+1)*diag[i],i,i)
    del trace,diag
    # Reverse derivative pairs by exchanging neighbour direction. The assembled
    # transpose at slot (node,d) is the forward value at (node+delta[d],26-d).
    d = np.arange(27)
    offsets = d%3-1+(d//3%3-1)*shape[2]+(d//9-1)*shape[1]*shape[2]
    for i,j in ((0,1),(0,2),(1,2)):
        a = integrate(grads[i],grads[j],scale[i]*scale[j]).reshape(n,27)
        mixed = lam*a
        for k,off in enumerate(offsets):
            lo,hi = max(0,-off),min(n,n-off)
            mixed[lo:hi,k] += a[lo+off:hi+off,26-k]
        blocks[i][j] = restrict(mixed,i,j)
        blocks[j][i] = blocks[i][j].T.tocsr()
    del a,mixed
    Kuu = sp.bmat(blocks,format="csr")
    del blocks
    Kuq = sp.vstack([restrict(integrate(-g,N,h),i,3)
                     for i,(g,h) in enumerate(zip(grads,scale))],format="csr")
    Kqu = Kuq.T.tocsr().astype(np.complex128)
    Kqu.data *= -1j*ce
    cond = integrate(grads[0],grads[0],scale[0]**2,True)
    cond += integrate(grads[1],grads[1],scale[1]**2,True)
    cond += integrate(grads[2],grads[2],az*scale[2]**2,True)
    mass = integrate(N,N)
    Kqq = restrict(cond+1j*cp*mass,3,3)
    S_fs = restrict(cond+1j*(cp+ce*beta)*mass,3,3)
    return Kuu,Kqu,S_fs,Kqq,Kuq
