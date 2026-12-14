"""Slab-parallel packed Looped + LBR. A single global coarse network, two fine grids."""
import argparse, gc, hashlib, json, platform, resource, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ncs_lbr'))
import strict as st
from recovery import project,acceptable
from slabs import Slabs
from restore import propose

def now():
    for i in (0,1): torch.cuda.synchronize(i)
    return time.perf_counter()

def peak():
    return dict(allocated_GiB=[torch.cuda.max_memory_allocated(i)/2**30 for i in (0,1)],
        reserved_GiB=[torch.cuda.max_memory_reserved(i)/2**30 for i in (0,1)],
        host_peak_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)

def reset():
    gc.collect()
    torch.cuda.empty_cache()
    for i in (0,1):torch.cuda.reset_peak_memory_stats(i)

def add_both(z):
    return z[0]+z[1].to(0,non_blocking=True)

def split(v):
    return [v,v.to(1,non_blocking=True)]

def norm(z):
    return add_both([a.norm().square() for a in z]).sqrt()

class Distributed:
    def __init__(self,net,g,case):
        self.g=g
        sc=st.ex.sc
        model=st.ex.optimized(net,'mixed')
        _,(cm,cb,*_)=sc.build(1,case)
        data=cm.precompute_batch(cb)
        gates=model.encode_material(data['static_feats'])
        inv=torch.stack([cb[k]/data[key] for k,key in zip(sc.FREE,('du','dv','dw','dp'))])
        self.mats=[[],[]]
        for axis,(x,y) in enumerate(zip(g.axes,sc.build_stretched_nodes_1d(cm.cfg))):
            P=np.stack([np.interp(x,y,col) for col in np.eye(len(y))],1)
            for i,dev in enumerate(g.devices):
                arr=P if axis!=2 else np.split(P,2,axis=0)[i]
                self.mats[i].append(torch.as_tensor(arr,device=dev,dtype=torch.complex64))
        def encode(r):
            # Restriction is a sum over owned nodes. Normalize only after reduction.
            xr=add_both(self.move(r,True))*inv
            packed=sc.pack_complex_4(*xr)
            rms=packed.square().mean().sqrt().clamp_min(1e-20)
            corr=rms*model.apply_vcycle(packed/rms,gates)
            return torch.stack(sc.unpack_complex_4_roller(corr,cb))
        self.encode=encode

    def move(self,fields,down):
        out=[]
        for v,mats in zip(fields,self.mats):
            for j in range(3):
                axis=-1-j if down else j-3
                M=mats[-axis-1]
                v=(v.transpose(axis,-1)@(M if down else M.T)).transpose(axis,-1)
            out.append(v)
        return out

    def apply(self,r,c):
        g=self.g
        up=self.move(split(c),False)
        z=[b/d for b,d in zip(r,g.diag)]
        for i in (0,1):z[i].add_(up[i].mul_(g.mask[i]),alpha=.25)
        del up
        y=g(z)
        for i in (0,1):z[i].addcdiv_(r[i]-y[i],g.diag[i],value=.18)
        return z

    def image(self,V,C,j):
        g=self.g
        r=[v[j].view(g.shape)*w for v,w in zip(V,g.W)]
        c=self.encode(r)
        C[j].copy_(c.flatten())
        z=self.apply(r,c)
        del r
        return [a.div_(w).flatten() for a,w in zip(g(z),g.W)]

    def reconstruct(self,V,C,coeff):
        n=len(coeff)
        y=torch.as_tensor(coeff,dtype=C.dtype,device=C.device)
        c=(C[:n].T@y).view(4,1,20,12,40)
        r=[(a[:n].T@b).view(self.g.shape).mul_(w) for a,b,w in zip(V,split(y),self.g.W)]
        return self.apply(r,c)

def arnoldi(pc,h,V,C,m,tol):
    beta=norm(h)
    for a,u,b in zip(V,h,split(beta)):a[0].copy_(u.flatten()/b)
    H=torch.zeros((m+1,m),device='cuda:0',dtype=h[0].dtype)
    for j in range(m):
        w=pc.image(V,C,j)
        k=j+1
        v=[a[:k] for a in V]
        for _ in range(2):
            coeff=add_both([project(a,b) for a,b in zip(v,w)])
            H[:k,j].add_(coeff)
            for i,t in enumerate(split(coeff)):w[i].sub_(v[i].T@t)
        hn=norm(w)
        H[k,j]=hn
        for i,t in enumerate(split(hn.clamp_min(1e-24))):V[i][k].copy_(w[i]/t)
        del w
        if k%4 and k!=m:continue
        small=H[:k+1,:k].cpu().numpy().astype(np.complex128)
        e=np.zeros(k+1,np.complex128)
        e[0]=float(beta)
        y=np.linalg.lstsq(small,e,rcond=1e-12)[0]
        if k==m or np.linalg.norm(e-small@y)<tol:
            return k,small,y

def solve(pc,cap,restart,tol):
    g=pc.g
    g.count=[0,0]
    for tile in g.tiles:tile.count=[0,0]
    t=now()
    wall_start=time.time()
    x=g.initial()
    h,err=g.residual(x)
    V=[torch.empty((restart+1,a.numel()),device=a.device,dtype=a.dtype) for a in h]
    C=torch.empty((restart,4*20*12*40),device='cuda:0',dtype=h[0].dtype)
    history=[[0,*err]]
    steps=0
    events=[]
    while steps<cap and max(err)>tol:
        k,H,y=arnoldi(pc,h,V,C,min(restart,cap-steps),tol)
        steps+=k
        dx=pc.reconstruct(V,C,y)
        for i in (0,1):x[i].add_(dx[i])
        del dx,h
        h,err=g.residual(x)
        history.append([steps,*err])
        if k==restart and steps<cap and max(err)>tol:
            ev=dict(step=steps,before=err,accepted=False)
            z=propose(pc,x,h,V,H,C,tol,ev)
            if z is not None:
                hz,ez=g.residual(z)
                ev.update(candidate=ez,accepted=acceptable(err,ez,tol))
                if ev['accepted']:
                    x,h,err=z,hz,ez
                    history.append([steps,*err])
                del hz
            del z
            events.append(ev)
        if steps%128==0 or steps<=32 or max(err)<=tol:
            print('step',steps,'%.6g %.6g'%tuple(err),'elapsed',round(now()-t,3),flush=True)
    elapsed=now()-t
    wall_end=time.time()
    counts=[a.count for a in g.tiles]
    assert counts==[g.count,g.count]
    return x,dict(steps=steps,tol=tol,restart=restart,cap=cap,u=err[0],q=err[1],passed=max(err)<=tol,
        solve_s=elapsed,history=history,events=events,attempts=len(events),accepted=sum(e['accepted'] for e in events),
        h8_calls_per_gpu=counts,owned_dof=[int(a.sum()) for a in g.mask],
        start_epoch=wall_start,end_epoch=wall_end,**peak())

