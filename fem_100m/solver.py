"""Body-fitted trilinear Biot FEM. Geometric multigrid with FP64 defect correction.
The only external data used by the solver are the case definition and k grid.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import argparse, ctypes as ct, hashlib, time, json, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RegularGridInterpolator
import torch
import mesh, direct

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"realistic_3d/comsol_verification"
CASE=mesh.load_case()
d=ct.c_double
i=ct.c_int
p=ct.c_void_p
lib=ct.CDLL(str(HERE/"build"/("biot.dll" if os.name=="nt" else "biot.so")))
lib.setup.argtypes=[i]*3+[d]*2+[p]*6
lib.apply.argtypes=[i]*3+[d]*3+[p]*9+[d]
lib.transfer.argtypes=[i]*5+[p]*6+[i]
D,S=torch.complex128,torch.complex64
def gpu(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to("cuda")
def ptr(*a):
    return tuple(x.data_ptr() if x is not None else None for x in a)
def check(rc):
    if rc: raise RuntimeError(f"CUDA kernel failed: {rc}")
def now():
    torch.cuda.synchronize()
    return time.perf_counter()
def digest(path):
    with open(path,"rb") as fp:
        h=hashlib.sha256()
        for buf in iter(lambda:fp.read(8<<20),b""):h.update(buf)
    return h.hexdigest()
def coeffs(grid):
    """Assemble 2D FE products reused for the y mass, derivative and stiffness."""
    v,quad=grid["p"],grid["quad"]
    n=len(v)
    key=quad[:,:,None].astype(np.int64)*n+quad[:,None,:]
    keys,slots=np.unique(key.reshape(-1),return_inverse=True)
    slots=slots.ravel().astype(np.int32)
    ind=np.searchsorted(keys,np.arange(n+1)*n).astype(np.int32)
    diag=np.searchsorted(keys,np.arange(n)*(n+1)).astype(np.int32)
    col=(keys%n).astype(np.int32)
    coef=np.zeros((len(keys),9))
    basis=np.empty((len(quad),4,4,4,2))
    positions=np.empty((len(quad),4,2))
    signs=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    cells=v[quad]
    def outer(a,b):return a[...,None]*b[...,None,:]
    for g,(r,s) in enumerate(signs/np.sqrt(3)):
        a,b=signs.T
        B=(1+a*r)*(1+b*s)/4
        dr=a*(1+b*s)/4
        ds=b*(1+a*r)/4
        xr,zr=(dr@cells).T
        xs,zs=(ds@cells).T
        det=xr*zs-xs*zr
        if min(det)<=0:raise ValueError("Invalid element")
        dx=(zs[:,None]*dr-zr[:,None]*ds)/det[:,None]
        dz=(xr[:,None]*ds-xs[:,None]*dr)/det[:,None]
        positions[:,g]=B@cells
        for k,(l,rhs) in enumerate(((B,B),(dx,dx),(dx,dz),(dz,dx),(dz,dz),(dx,B),(dz,B),(B,dx),(B,dz))):
            val=det[:,None,None]*outer(l,rhs)
            coef[:,k]+=np.bincount(slots,weights=val.ravel(),minlength=len(keys))
            if k==0:basis[:,g,:,:,1]=val
            if k==1:basis[:,g,:,:,0]=val
            if k==4:basis[:,g,:,:,0]+=val
    return ind,col,coef,diag,slots,basis,positions

def conductivity(positions,grid):
    txt=(SRC/CASE["log10k_grid_file"]).read_text().splitlines()
    start=txt.index("% Grid")+1
    x,y,z=[np.fromstring(s,sep=" ") for s in txt[start:start+3]]
    logk=np.fromstring(" ".join(txt[txt.index("% Data")+1:]),sep=" ").reshape(len(z),len(y),len(x))
    table=RegularGridInterpolator((x,z),logk.transpose(2,0,1))
    a=table(np.clip(positions,[x[0],z[0]],[x[-1],z[-1]]))
    yy=grid["y"]
    gp=(yy[:-1,None]+np.diff(yy)[:,None]*(.5+.5*np.array([-1,1])/np.sqrt(3))).ravel()
    gp=gp.clip(y[0],y[-1])
    lo=(np.searchsorted(y,gp)-1).clip(0,len(y)-2).astype(np.int32)
    return a,lo,(gp-y[lo])/(y[lo+1]-y[lo])

def csr(mat):
    a=mat.tocsr()
    return tuple(map(gpu,[a.indptr.astype(np.int32),a.indices.astype(np.int32),a.data.astype(np.float32)]))
def transfer(src,target,x,out=None):
    add=out is not None
    if out is None:out=torch.empty(target.shape,dtype=x.dtype,device=x.device)
    P=src.R if src.n2>target.n2 else target.P
    check(lib.transfer(x.dtype==D,src.n2,src.ny,target.n2,target.ny,*ptr(*P,target.flag,x,out),int(add)))
    return out

class Grid:
    def __init__(self,level,coarse=None):
        self.level=level
        self.coarse=coarse
        m=self.mesh=mesh.make(level)
        x,z=m["p"].T
        yy=m["y"]
        self.n2,self.ny=len(x),len(yy)
        self.shape=(4,self.n2,self.ny)
        self.h=CASE["ly"]/(self.ny-1)
        self.lam=2*CASE["nu"]/(1-2*CASE["nu"])
        self.storage=CASE["G0_pa"]*CASE["storage_pa_inv"]
        fixed=(z==0)|m["wall"]
        flag=np.where(fixed,0,7).astype(np.int32)
        flag[np.abs(x)==CASE["lx"]/2]&=6
        flag[z!=CASE["hs"]]|=8
        self.flag=gpu(flag)
        self.count=[int(np.count_nonzero(flag&(1<<k)))*(self.ny-2*(k==1)) for k in range(4)]
        self.top=np.where(z==CASE["hs"])[0]
        self.top=self.top[np.argsort(x[self.top])]
        self.itop=gpu(self.top.astype(np.int64))
        xt=x[self.top]
        self.pressure=gpu(np.exp(-1j*(xt[:,None]*CASE["kx"]+yy*CASE["ky"])))
        def line_load(axis,k):
            h=np.diff(axis)
            v=np.zeros(len(axis),np.complex128)
            for u in .5+np.array([-1,1])/(2*np.sqrt(3)):
                y=.5*h*np.exp(-1j*k*(axis[:-1]+u*h))
                v[:-1]+=(1-u)*y
                v[1:]+=u*y
            return v
        self.force=gpu(-np.outer(line_load(xt,CASE["kx"]),line_load(yy,CASE["ky"])))
        if coarse:
            ids,w=mesh.prolong(coarse.mesh,m)
            P=sp.coo_matrix((w.ravel(),(np.repeat(np.arange(self.n2),4),ids.ravel())),
                             shape=(self.n2,coarse.n2))
            P.eliminate_zeros()
            self.P,self.R=csr(P),csr(P.T)
        else:
            self.lu=direct.Coarse(m,CASE)
        ind,col,coeff,diag,slots,basis,points=coeffs(m)
        diff=torch.zeros((len(col),3,self.ny),device="cuda",dtype=torch.float64)
        self.params=tuple(map(gpu,(ind,col,coeff)))+(diff,self.flag,gpu(diag))
        logs,lo,wt=conductivity(points,m)
        args=tuple(map(gpu,(basis,logs,lo,wt,slots)))
        scale=CASE["G0_pa"]*CASE["period_s"]/(CASE["gamma_w"]*2*np.pi)
        check(lib.setup(len(m["quad"]),self.ny,logs.shape[-1],scale,self.h,*ptr(*args,diff)))
        torch.cuda.synchronize()

    def apply(self,x,b=None,omega=0.,out=None):
        if out is None:out=torch.empty_like(x)
        check(lib.apply(x.dtype==D,self.n2,self.ny,self.h,self.lam,self.storage,
                        *ptr(*self.params,x,b,out),omega))
        return out
    def defects(self,x):
        defect=self.apply(x)
        defect.neg_()
        defect[2,self.itop]+=self.force
        return defect
    def lift(self):
        x=torch.zeros(self.shape,device="cuda",dtype=D)
        x[3,self.itop]=self.pressure
        return x
    def cycle(self,b,weights,x=None):
        if self.level==0:
            return gpu(self.lu.solve(b.cpu().numpy())).to(b.dtype)
        if x is None:x=torch.zeros_like(b)
        tmp=torch.empty_like(b)
        for w in weights:
            self.apply(x,b,w,tmp)
            x,tmp=tmp,x
        self.apply(x,b,0.,tmp)
        bc=transfer(self,self.coarse,tmp)
        xc=self.coarse.cycle(bc,weights)
        transfer(self.coarse,self,xc,x)
        for w in reversed(weights):
            self.apply(x,b,w,tmp)
            x,tmp=tmp,x
        return x

def norms(a):
    return np.array([float(torch.linalg.vector_norm(t)) for t in (a[:3],a[3])])

def check0(g):
    ref=g.lu
    trial=np.random.default_rng(70).standard_normal((2,*g.shape))
    a=trial[0]+1j*trial[1]
    a[~ref.free]=ref.lift[~ref.free]
    y=(ref.matrix@a.ravel()).reshape(a.shape)
    y[~ref.free]=0
    rel=lambda v,f:float(np.linalg.norm(v-f)/np.linalg.norm(f))
    err=rel(g.apply(gpu(a)).cpu().numpy(),y)
    b=g.defects(g.lift())
    calc=g.lift().cpu().numpy()+ref.solve(b.cpu().numpy())
    sol=ref.solution()
    dif=rel(calc,sol)
    true=norms(g.defects(gpu(sol)))/norms(b)
    print("Direct crosscheck",err,dif,true,flush=True)
    assert max(err,dif,*true)<1.e-11 and np.count_nonzero(ref.free)==sum(g.count)
    return dict(matrix=err,field=dif,relative_residual=true.tolist())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--level",type=int,default=5)
    ap.add_argument("--start",type=int,default=1)
    ap.add_argument("--tol",type=float,default=1e-8)
    ap.add_argument("--save-from",type=int,default=4)
    ap.add_argument("--out",type=Path,default=HERE/"results")
    ap.add_argument("--weights",type=float,nargs="+",default=[.18,.25,.52,2.45])
    ap.add_argument("--batch",type=int,default=3)
    ap.add_argument("--cap",type=int,default=240)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    init=now()
    print(torch.cuda.get_device_name(),torch.__version__,torch.cuda.mem_get_info(),flush=True)
    prev=x=None
    history=[]
    for l in range(a.level+1):
        t=now()
        g=Grid(l,prev)
        if l==0:chk=check0(g)
        rec=dict(level=l,n2=g.n2,ny=g.ny,elements=len(g.mesh["quad"])*(g.ny-1),
                 dof=sum(g.count),counts=g.count,build=now()-t)
        print(rec,flush=True)
        history.append(rec)
        if l<a.start-1:
            prev=g
            continue
        if l==a.start-1 and l>0:
            x=gpu(np.load(a.out/f"L{l}.npy"))
            assert tuple(x.shape)==g.shape
            prev=g
            continue
        if l==0:
            x=gpu(g.lu.solution())
            prev=g
            continue
        if l==5:assert sum(g.count)>100000000
        t=now()
        torch.cuda.empty_cache()
        y0=g.lift()
        b=g.defects(y0)
        scale=norms(b)
        del b,y0
        x=transfer(prev,g,x)
        x[3,g.itop]=g.pressure
        rec["rhs"]=scale.tolist()
        rec["trace"]=[]
        tol=a.tol if l>=min(a.level,a.save_from) else max(2.e-5,a.tol)
        steps=0
        while True:
            r=g.defects(x)
            err=norms(r)/scale
            elapsed=now()-t
            rec["trace"].append([steps,*err.tolist(),elapsed])
            print("L",l,steps,"%.5e %.5e"%tuple(err),round(elapsed,3),"s",
                  round(torch.cuda.max_memory_allocated()/2**30,3),"GiB",flush=True)
            if max(err)<=tol:
                del r
                break
            if not np.all(np.isfinite(err)) or max(err)>1e5 or steps>=a.cap:
                (a.out/"trace_failed.json").write_text(json.dumps(history,indent=2))
                raise RuntimeError("residual check failed")
            b=r.to(S)
            del r
            dx=None
            for _ in range(a.batch):
                dx=g.cycle(b,a.weights,dx)
                steps+=1
            x.add_(dx)
            del dx,b
        rec.update(solve=now()-t,tol=tol,steps=steps,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        if l>=a.save_from:
            path=a.out/f"L{l}.npy"
            np.save(path,x.cpu().numpy())
            rec["sha256"]=digest(path)
        prev=g
        results=dict(case=CASE["case_id"],gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                     low_precision="complex64",residual="complex128",weights=a.weights,batch=a.batch,
                     direct=chk,levels=history,total_elapsed=now()-init)
        (a.out/"run.json").write_text(json.dumps(results,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
