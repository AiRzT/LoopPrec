"""Single-GPU FP64 FGMRES, additive DualLoop branch from ncs_flume/time_lbr.py.
The same linear solve and stopping rule are used with every right preconditioner.
"""
from case3d import *
import time,torch,hashlib
from scipy import sparse as sp
from time_lbr import sparse,prolongation,DISP_SCALE,RealisticDualLoopMPM3D,BatchedRealisticTimeMPM3D
dev='cuda'
def tensor(x,dtype=torch.float64):
    return torch.as_tensor(x,dtype=dtype,device=dev)
def tick():
    torch.cuda.synchronize()
    return time.perf_counter()
def capture(func):
    for _ in range(3): func()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        ret=func()
    return graph,ret

class Solver:
    def __init__(self,s,method,tol=1.e-6,m=40):
        self.s=s
        self.method=method
        self.tol=tol
        self.m=m
        self.weights_sha=None
        def empty(*dims):
            return torch.empty(dims,device=dev,dtype=torch.float64)
        self.V=empty(m+1,s.ndof).zero_()
        self.Z=empty(m,s.ndof)
        self.W=empty(s.ndof).fill_(1.)
        self.H=empty(m,m+1)
        self.ptr=tensor([0],torch.long)
        self.v=self.W.clone()
        self.free=tensor(np.flatnonzero(s.mask),torch.long)
        self.g=tensor(np.ones(s.geom.n_mp))
        self.diagboost=empty(s.ndof).zero_()
        self.diagboost[s.nu:]=tensor(s.ce*s.mv*s.data['nodal_vol'][s.qf])
        self.a=tensor(1.)
        # Form the (unchanged) structure once and map the 6 current stiffness blocks to CSR.
        e=s.update
        P=prolongation(s)
        self.P=sparse(P,dev)
        self.Pt=sparse(P.T,dev)
        self.nc=P.shape[1]
        U=e(np.ones(e.nactive))
        self.inv=empty(self.nc,self.nc)
        self.coarse={}
        self.inv_error=[]
        self.tails={}
        for a in (1.,1.5):
            _,Q,B=s.stages_for(a)
            mat=sp.bmat([[U,s.C],[B,Q]],format='csr')
            mat.sort_indices()
            if a==1.:
                self.A=sparse(mat,dev)
                self.val=self.A.values()
                self.nnz=mat.nnz
                ids=np.repeat(np.arange(s.ndof),np.diff(mat.indptr))
                self.diag=tensor(np.flatnonzero(ids==mat.indices),torch.long)
                self.uid=tensor(np.flatnonzero((ids<s.nu)&(mat.indices<s.nu)),torch.long)
                self.cut=int(mat.indptr[s.nu])
                ix=mat.indices
                ip=mat.indptr
            assert np.array_equal(mat.indices,ix) and np.array_equal(mat.indptr,ip)
            self.tails[a]=tensor(mat.data[self.cut:])
            Mc=tensor((P.T@(mat@P)).toarray())
            self.coarse[a]=torch.linalg.inv(Mc).contiguous()
            b=torch.cos(torch.arange(len(Mc),device=dev,dtype=torch.float64))
            self.inv_error.append(float(torch.linalg.vector_norm(Mc@(self.coarse[a]@b)-b)/b.norm()))
            assert self.inv_error[-1]<1e-7
        self.wa=[sparse(w,dev) for w in e.weights]
        self.pen=tensor(e.penalty)
        self.sel=tensor(e.slots,torch.long)
        self.active=tensor(np.flatnonzero(s.active),torch.long)
        self.set_bdf(1.)
        self.D=empty(s.ndof)
        if self.method=='loop':
            path=here.parent/'ncs_flume/time_inputs/dl_t.pt'
            self.weights_sha=hashlib.sha256(path.read_bytes()).hexdigest()
            self.net=RealisticDualLoopMPM3D(base=16)
            self.net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            self.net=self.net.eval().requires_grad_(False).to(dev,memory_format=torch.channels_last_3d)
            self.tmp=BatchedRealisticTimeMPM3D(s.geom,s.cfg,torch.device(dev))
            self.cb={}
            for k in ('vol_mp','kr_mp','pen_conn','pen_N','pen_w','u_free','v_free','w_free','flu_free','nodal_vol','active_node'):
                x=s.data[k]
                if x.size==s.geom.n_nodes:x=x.reshape(s.shape)
                self.cb[k]=tensor(x[None],torch.long if k=='pen_conn' else torch.bool if x.dtype==np.bool_ else torch.float32)
            for k,v in [('cp_num',s.cp),('ce_num',s.ce),('p0_pa',s.spec.p0_pa),('period',s.spec.period)]:
                self.cb[k]=tensor([v],torch.float32)
            self.scale=torch.ones(s.ndof,dtype=torch.float32,device=dev)
            self.scale[:s.nu]=DISP_SCALE
            self.context,self.gates=capture(self.encode)
        self.assembler,_=capture(self.assemble)
        self.assembler.replay()
        self.iteration,_=capture(self.one)
        self.steps=0
        self.neural_calls=0
        self.solve_s=0.
        self.max_linear=0.
        self.nsolve=0
        self.nactive=0
        self.maxiter=0
    def set_bdf(self,a):
        self.a.fill_(a)
        self.inv.copy_(self.coarse[a])
        self.val[self.cut:].copy_(self.tails[a])
    def encode(self):
        step=self.tmp.precompute_step(self.cb,self.g[None].float(),a_bdf=self.a.float())
        return self.net.encode_step_context(step['step_feats'].contiguous(memory_format=torch.channels_last_3d))
    def assemble(self):
        ga=self.g.index_select(0,self.active)
        out=[w@ga for w in self.wa]
        for j in (0,3,5):out[j].add_(self.pen)
        self.val.index_copy_(0,self.uid,torch.cat(out).index_select(0,self.sel))
        self.D.copy_(self.val.index_select(0,self.diag)+self.a*self.diagboost)
    def precond(self,r):
        diag=r/self.D
        if self.method=='gmg':
            # Multiplicative V(2,2), damped Jacobi with the augmented diagonal.
            z=.22*diag
            z=z+.22*(r-self.A@z)/self.D
            z=z+self.P@(self.inv@(self.Pt@(r-self.A@z)))
            for _ in range(2):
                z=z+.22*(r-self.A@z)/self.D
            return z
        z=diag+self.P@(self.inv@(self.Pt@r))
        if self.method=='loop':
            u=torch.zeros(4*self.s.geom.n_nodes,dtype=torch.float32,device=dev)
            u.index_copy_(0,self.free,diag.float()*self.scale)
            u=u.view(1,4,*self.s.shape)
            rms=u.square().mean().sqrt().clamp_min(1.e-20)
            y=self.net.apply_vcycle((u/rms).contiguous(memory_format=torch.channels_last_3d),self.gates)
            neural=y.flatten().index_select(0,self.free)*(rms/self.scale)
            z=z+.25*neural
        return z+.18*(r-self.A@z)/self.D
    def one(self):
        z=self.precond(self.W*self.v)
        self.Z.index_copy_(0,self.ptr,z[None])
        y=(self.A@z)/self.W
        h=self.V@y
        y=y-self.V.T@h
        u=self.V@y
        y=y-self.V.T@u
        hn=y.norm()
        self.v.copy_(y/hn.clamp_min(1e-30))
        self.V.index_copy_(0,self.ptr+1,self.v[None])
        self.H.index_copy_(0,self.ptr,(h+u).index_copy(0,self.ptr+1,hn.view(1))[None])
        self.ptr.add_(1)
    def solve(self,b,x):
        tic=time.perf_counter()
        p=self.s.nu
        self.assembler.replay()
        self.W[:p].copy_(b[:p].norm().clamp_min(1.e-20))
        self.W[p:].copy_(b[p:].norm().clamp_min(1.e-20))
        self.nsolve+=1
        its=0
        while True:
            r=(b-self.A@x)/self.W
            e=torch.stack((r[:p].norm(),r[p:].norm())).cpu().numpy()
            if not np.isfinite(e).all() or its>=480:raise ArithmeticError((self.method,its,e))
            if max(e)<=self.tol:break
            if not its and self.method=='loop':self.context.replay()
            beta=np.linalg.norm(e)
            self.v.copy_(r/beta)
            self.V.zero_()
            self.V[0].copy_(self.v)
            self.ptr.zero_()
            for i in range(1,self.m+1):
                self.iteration.replay()
                if i%4 and i!=self.m:continue
                h=self.H[:i,:i+1].T.cpu().numpy()
                f=np.zeros(i+1);f[0]=beta
                c=np.linalg.lstsq(h,f,rcond=1.e-13)[0]
                if i==self.m or np.linalg.norm(f-h@c)<=self.tol:break
            its+=i
            x=x+self.Z[:i].T@tensor(c)
        self.steps+=its
        if self.method=='loop':self.neural_calls+=its
        self.max_linear=max(self.max_linear,*e)
        self.maxiter=max(self.maxiter,its)
        self.nactive+=int(its>0)
        self.solve_s+=time.perf_counter()-tic
        return x,e

