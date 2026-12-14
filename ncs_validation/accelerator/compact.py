"""H8 tensor contractions for a single harmonic solve with 2^3 material points/cell."""
from core import *

def grouped(m, b, tile=196608):
    assert m.cfg.n_sub == 2 and b['vol_mp'].size(0) == 1
    cn = m.conn[::8].contiguous()
    # First material point at (1/4,1/4,1/4), first corner derivative = -9/16.
    inv = [d[::8,0].contiguous()/(-9/16) for d in (m.gx,m.gy,m.gz)]
    T = torch.cat([d[:8]/h[0] for d,h in zip((m.gx,m.gy,m.gz),inv)]+[m.N[:8]])
    T = T.to(torch.complex64).contiguous()
    TT = T.T.contiguous()
    vol = b['vol_mp'].view(-1,8)
    kr = b['kr_mp'].view(-1,8)
    mask = torch.stack([b[k] for k in FREE])
    pc, N, pw = b['pen_conn'][0], b['pen_N'][0], b['pen_w'][0]
    def op(x):
        flat = x.view(4,-1)
        y = torch.zeros_like(flat)
        for start in range(0,len(cn),tile):
            s = slice(start,start+tile)
            nodes = cn[s]
            g = (flat[:,nodes] @ TT).view(4,-1,4,8)
            for j in range(3):
                g[:,:,j] *= inv[j][s,None]
            dil = g[0,:,0]+g[1,:,1]+g[2,:,2]
            shift = m.lam*dil-g[3,:,3]
            f = torch.zeros_like(g)
            f[:3,:,:3] = g[:3,:,:3]+g[:3,:,:3].transpose(0,2)
            for j in range(3):
                f[j,:,j] += shift
            f[3,:,:3] = g[3,:,:3]*kr[s,None,:]
            f[3,:,3] = 1j*(b['mp_num']*g[3,:,3]+b['me_num']*dil)
            del g
            f *= vol[s,None,:]
            for j in range(3):
                f[:,:,j] *= inv[j][s,None]
            values = f.view(4,-1,32) @ T
            del f
            y.scatter_add_(1,nodes.flatten().expand(4,-1),values.flatten(1))
        up = (flat[:3,pc]*N).sum(-1)
        y[:3].scatter_add_(1,pc.flatten().expand(3,-1),((pw*up).unsqueeze(-1)*N).flatten(1))
        return y.view_as(x) * mask
    return op

def multilevel(m,b,case,levels):
    free = torch.stack([b[k] for k in FREE])
    terms=[]
    for lev in levels:
        _,(cm,cb,*rest)=build(lev,case)
        pc=cm.precompute_batch(cb)
        inv=torch.stack([cb[k]/pc[d] for k,d in zip(FREE,('du','dv','dw','dp'))])
        P=[]
        for f,c in zip(build_stretched_nodes_1d(m.cfg),build_stretched_nodes_1d(cm.cfg)):
            h=np.stack([np.interp(f,c,v) for v in np.eye(len(c))],1)
            P.append(torch.as_tensor(h,device=free.device,dtype=torch.complex64))
        terms.append((inv,P))
        del cm, cb, rest, pc
    def corr(r):
        z=0
        for inv,P in terms:
            v=r
            for j in (0,1,2):
                v=(v.transpose(-1-j,-1) @ P[j]).transpose(-1-j,-1)
            v*=inv
            for j in (2,1,0):
                v=(v.transpose(-1-j,-1) @ P[j].T).transpose(-1-j,-1)
            z=z+v
        return z * free
    return corr

def compare(system):
    m,b,x0,rhs,weights,ref=system
    fast=grouped(m,b)
    x=torch.randn_like(x0)*torch.stack([b[k] for k in FREE])
    a=ref(x)
    y=fast(x)
    errors=[float((v-w).norm()/v.norm()) for v,w in zip(a,y)]
    if not all(e<2e-6 for e in errors):
        raise RuntimeError(errors)
    del a,y
    samples=[]
    for i in range(6):
        row=[0,0]
        for idx in (i%2,1-i%2):
            fn=(ref,fast)[idx]
            t=now()
            for j in range(4):
                fn(x)
            row[idx]=(now()-t)*250
        samples.append(row)
    return fast, dict(rel=errors,ms=samples)
