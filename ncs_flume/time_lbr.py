"""Real time-domain LBR extension on two devices for the compact laboratory grids.

Card 0 computes the evolving physical operator, frozen DualLoop correction,
orthogonalization and the two-branch minimax correction. Card 1 computes a
coupled Galerkin correction at every iteration. The coarse inverse is frozen
at the first matrix for each BDF coefficient. Only the preconditioner is
lagged. Both LBR and AMG solve the current, unmodified physical equations.
"""
from time_system import np,sp,torch,time,here
from ncs_lbr.recovery import minimax,acceptable
from realistic_3d.realistic_models_3d import RealisticDualLoopMPM3D,DISP_SCALE
from realistic_3d.realistic_time_mpm_3d import BatchedRealisticTimeMPM3D
from hashlib import sha256

def prolongation(system):
    """Every second node plus the two ends, retaining all free coarse nodes."""
    mats=[]; nodes=[]
    for x in system.axes:
        coarse=np.unique(np.r_[np.arange(0,len(x),2),len(x)-1])
        nodes.append(coarse)
        P=np.column_stack([np.interp(x,x[coarse],row) for row in np.eye(len(coarse))])
        mats.append(sp.csr_matrix(P))
    P=sp.kron(sp.kron(mats[0],mats[1],format='csr'),mats[2],format='csr')
    idx=np.ravel_multi_index(np.ix_(*nodes),system.shape).ravel()
    return sp.block_diag([P[f][:,f[idx]] for f in system.mask.reshape(4,-1)],format='csr')

def sparse(A,device):
    A=A.tocsr()
    A.sort_indices()
    return torch.sparse_csr_tensor(torch.as_tensor(A.indptr,dtype=torch.int32,device=device),
        torch.as_tensor(A.indices,dtype=torch.int32,device=device),
        torch.as_tensor(A.data,dtype=torch.float64,device=device),size=A.shape,device=device)

def tensor(x,device):
    return torch.as_tensor(x,dtype=torch.float64,device=device)

class Dual:
    label='DualLoop + time LBR + Galerkin'
    def __init__(self,system):
        assert torch.cuda.device_count()==2
        self.dev,self.aux=torch.device('cuda:0'),torch.device('cuda:1')
        self.system=s=system
        self.P=prolongation(s)
        self.Pg=sparse(self.P,self.aux)
        self.Pt=sparse(self.P.T,self.aux)
        self.coarse={}
        self.inv_err={}
        self.calls=[0,0]
        self.recovered=0
        self.attempts=0
        self.weights=here/'time_inputs/dl_t.pt'
        self.mass=tensor(s.data['nodal_vol'][s.qf],self.dev)
        self.model=RealisticDualLoopMPM3D(base=16)
        self.model.load_state_dict(torch.load(self.weights,map_location='cpu',weights_only=True))
        self.model=self.model.to(self.dev).eval().requires_grad_(False)
        self.tmp=BatchedRealisticTimeMPM3D(s.geom,s.cfg,self.dev)
        d=s.data
        self.cb={}
        for k in ('vol_mp','kr_mp','pen_conn','pen_N','pen_w','u_free','v_free','w_free','flu_free','nodal_vol','active_node'):
            arr=d[k]
            if arr.size==s.geom.n_nodes:arr=arr.reshape(s.shape)
            self.cb[k]=torch.as_tensor(arr[None],dtype=torch.long if k=='pen_conn' else
                    torch.bool if arr.dtype==np.bool_ else torch.float32,device=self.dev)
        for k,v in [('cp_num',s.cp),('ce_num',s.ce),('p0_pa',s.spec.p0_pa),('period',s.spec.period)]:
            self.cb[k]=torch.tensor([v],device=self.dev,dtype=torch.float32)
        self.index=torch.as_tensor(np.flatnonzero(s.mask),device=self.dev)
        self.scale=torch.ones(s.ndof,dtype=torch.float32,device=self.dev)
        self.scale[:s.nu]=DISP_SCALE

    def info(self):
        return dict(backend='two CUDA devices',torch=str(torch.__version__),
            device_names=[torch.cuda.get_device_name(i) for i in [0,1]],
            weights_sha256=sha256(self.weights.read_bytes()).hexdigest(),
            neural_calls_gpu0=self.calls[0],galerkin_calls_gpu1=self.calls[1],
            accepted=self.recovered,attempts=self.attempts,coarse_dimension=self.P.shape[1],
            coarse_inverse_test=self.inv_err,peak_mib=[torch.cuda.max_memory_allocated(i)/2**20 for i in [0,1]])

    def precondition(self,r):
        # The two branches take the same physical residual as input.
        other=r.to(self.aux,non_blocking=True)
        correction=self.Pg@(self.coarse[self.a]@(self.Pt@other))
        self.calls[1]+=1
        diagonal=r/self.D
        packed=torch.zeros(4*self.system.geom.n_nodes,dtype=torch.float32,device=self.dev)
        packed.index_copy_(0,self.index,diagonal.float()*self.scale)
        packed=packed.view(1,4,*self.system.shape)
        rms=packed.square().mean().sqrt().clamp_min(1.e-20)
        net=self.model.apply_vcycle(packed/rms,self.gates)
        nn=net.flatten().index_select(0,self.index)*(rms/self.scale)
        self.calls[0]+=1
        z=diagonal+.25*nn+correction.to(self.dev,non_blocking=True)
        return z+.18*(r-self.A@z)/self.D

    def branch(self,v):
        r=self.W*v
        z=r/self.D
        z=z+.18*(r-self.A@z)/self.D
        return z,(self.A@z)/self.W

    def recover(self,h,x,V,Z,H,tol):
        # For A=[[U,C],[-a*ce*C.T,Q]], J=diag(I,-I/(a*ce)) gives A.T=J A J^-1.
        # K=W^-1 A (1.18 D^-1 - .18 D^-1 A D^-1) W has K.T=M K M^-1.
        M=self.W.square()/self.D
        M[self.system.nu:]*=-1./(self.a*self.system.ce)
        adj=M*self.branch(h/M)[1]
        u,l=self.branch(V[:-1].T@(V[:-1]@adj))
        pinv=tensor(np.linalg.pinv(H,rcond=1.e-10),self.dev)
        HH=tensor(H,self.dev)
        p=pinv@(V@l)
        e=l-V.T@(HH@p)
        k0=self.system.nu
        q=pinv@(V[:,:k0]@h[:k0])
        k=V.T@(HH@q)
        cols=torch.stack([e,k,h])
        gram=torch.stack([v@v.T for v in (cols[:,:k0],cols[:,k0:])]).cpu().numpy()
        scales=np.sqrt(gram.sum(axis=0).diagonal())
        keep=[0] if scales[0]>1.e-5*float(l.norm()) else []
        if scales[1]>1.e-6*scales[2]:keep.append(1)
        if not keep or not np.isfinite(scales).all() or scales[2]<=0:return None
        norms=np.sqrt(gram[:,-1,-1].real)
        ids=keep+[2]
        scales=scales[ids];scales[-1]=1.
        gram=gram[:,ids,:][:,:,ids]/(scales[:,None]*scales[None,:])
        c,metrics=minimax(gram,norms,tol,mu=1.e-6)
        if not metrics['obj']<1.-1.e-7 or metrics['gap']>1.e-6:return None
        ab=np.zeros(2)
        ab[keep]=c/scales[:-1]
        return x+ab[0]*u+Z.T@(ab[1]*q-ab[0]*p)

    def solve(self,A,U,B,Q,g,a,b,W,x,tol):
        start=time.monotonic()
        s=self.system
        self.A=sparse(A,self.dev)
        self.W=tensor(W,self.dev)
        self.a=a
        self.D=tensor(A.diagonal(),self.dev)
        self.D[s.nu:]+=a*s.ce*s.mv*self.mass
        rhs=tensor(b,self.dev)
        x=tensor(x,self.dev)
        def residual(v):
            h=(rhs-self.A@v)/self.W
            norms=torch.stack((h[:s.nu].norm(),h[s.nu:].norm())).cpu().numpy()
            if not np.isfinite(norms).all():raise FloatingPointError('nonfinite residual')
            return h,norms
        h,err=residual(x)
        if max(err)<=tol:
            return x.cpu().numpy(),dict(iterations=0,attempts=0,accepted=0,setup_s=time.monotonic()-start)
        if a not in self.coarse:
            coarse=(self.P.T@(A@self.P)).toarray()
            matrix=tensor(coarse,self.aux)
            inv=torch.linalg.inv(matrix)
            test=torch.cos(torch.arange(len(coarse),device=self.aux,dtype=torch.float64))
            err_inv=float((matrix@(inv@test)-test).norm()/test.norm())
            if not err_inv<1.e-7:raise ArithmeticError(('Galerkin',err_inv))
            self.inv_err[str(a)]=err_inv
            self.coarse[a]=inv.contiguous()
        pre=self.tmp.precompute_step(self.cb,torch.as_tensor(g[None],dtype=torch.float32,device=self.dev),a_bdf=a)
        self.gates=self.model.encode_step_context(pre['step_feats'])
        prep=time.monotonic()-start
        count=accept=tries=0
        m=16
        while max(err)>tol:
            if count>=1024:raise ArithmeticError(('LBR iteration cap',count,err))
            if count==128:m=48
            V=torch.empty((m+1,s.ndof),dtype=torch.float64,device=self.dev)
            Z=torch.empty_like(V[1:])
            H=torch.zeros((m+1,m),dtype=torch.float64,device=self.dev)
            beta=h.norm();V[0]=h/beta
            for j in range(m):
                count+=1
                n=j+1
                Z[j]=self.precondition(V[j]*self.W)
                y=(self.A@Z[j])/self.W
                for _ in range(2):
                    c=V[:n]@y
                    H[:n,j]+=c
                    y-=V[:n].T@c
                H[n,j]=y.norm()
                V[n]=y/H[n,j].clamp_min(1.e-25)
                if n%4==0:
                    small=H[:n+1,:n].cpu().numpy()
                    f=np.zeros(n+1);f[0]=float(beta)
                    coef=np.linalg.lstsq(small,f,rcond=1.e-13)[0]
                    if n==m or np.linalg.norm(f-small@coef)<=tol:break
            x=x+Z[:n].T@tensor(coef,self.dev)
            h,err=residual(x)
            if n==m and max(err)>tol:
                tries+=1
                candidate=self.recover(h,x,V,Z,small,tol)
                if candidate is not None:
                    hc,ec=residual(candidate)
                    if acceptable(err,ec,tol):
                        x,h,err=candidate,hc,ec
                        accept+=1
        self.recovered+=accept
        self.attempts+=tries
        return x.cpu().numpy(),dict(iterations=count,attempts=tries,accepted=accept,setup_s=prep)

