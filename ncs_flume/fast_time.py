"""Accelerated time_lbr.Dual. Use in place of the original Dual.

A is always the current matrix. Only the BDF-specific Galerkin inverse is
lagged. Device 0 captures the dense neural path, device 1 receives the
current residual for a simultaneous Galerkin solve. The nonlinear trajectory
and its external CPU acceptance test remain in time_system.Model.
"""
import os
from time_lbr import Dual as Original, tensor, sparse, torch, np, time
from ncs_lbr.recovery import acceptable


class Dual(Original):
    label='DualLoop + time LBR + Galerkin (graph)'
    def __init__(self,system):
        super().__init__(system)
        self.restart=int(os.getenv('LBR_RESTART','32'))
        if not (4<=self.restart<=64 and self.restart%4==0):
            raise ValueError('LBR_RESTART must be a multiple of 4 in [4,64]')
        m=max(self.restart,48)
        n=system.ndof
        def empty(*shape):
            return torch.empty(shape,device=self.dev,dtype=torch.float64)
        self.V=empty(m+1,n)
        self.Z=empty(m,n)
        self.H=empty(m+1,m)
        self.D=empty(n)
        self.W=empty(n)
        self.r0=empty(n)
        self.gates=None
        self.mat=None
        self.last_a=None
        self.last_g=None
        self.fast=os.getenv('LBR_GRAPHS','1')!='0'
        self.network_graph=None
        self.cached_contexts=0
        self.graph_calls=0
        self.copy_count=0
        self.early=0

    def info(self):
        return dict(super().info(),restart=self.restart,graph_calls=self.graph_calls,
                    cached_contexts=self.cached_contexts,initial_accepted=self.early,
                    csr_value_updates=self.copy_count,precision='FP64 Krylov and residual, FP32 network')

    def _neural(self):
        diagonal=self.r0/self.D
        u=torch.zeros(4*self.system.geom.n_nodes,dtype=torch.float32,device=self.dev)
        u.index_copy_(0,self.index,diagonal.float()*self.scale)
        u=u.view(1,4,*self.system.shape)
        rms=u.square().mean().sqrt().clamp_min(1.e-20)
        y=self.model.apply_vcycle(u/rms,self.gates)
        nn=y.flatten().index_select(0,self.index)*(rms/self.scale)
        return diagonal+.25*nn

    def _context(self,g,a):
        if a==self.last_a and np.array_equal(g,self.last_g):
            self.cached_contexts+=1
            return
        step=self.tmp.precompute_step(self.cb,torch.as_tensor(g[None],
                    dtype=torch.float32,device=self.dev),a_bdf=a)
        gates=self.model.encode_step_context(step['step_feats'])
        # Keep the gate pointers stable across graph replays, but replace their
        # values whenever either the stiffness field or the BDF factor changes.
        if self.gates is None:
            self.gates=tuple(tuple(v.contiguous().clone() for v in pair) for pair in gates)
        else:
            for old,new in zip(self.gates,gates):
                for dst,src in zip(old,new):
                    dst.copy_(src)
        self.last_a=a
        self.last_g=g.copy()
        if self.fast and self.network_graph is None:
            self.r0.fill_(1.)
            with torch.cuda.device(self.dev):
                stream=torch.cuda.Stream(device=self.dev)
                stream.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._neural()
                stream.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    self.network_out=self._neural()
                self.network_graph=graph

    def precondition(self,r):
        # Issue the input transfer first. No synchronization to the CPU for
        # either branch. Output is consumed after the peer copy on device 0.
        other=r.to(self.aux,non_blocking=True)
        self.r0.copy_(r)
        if self.fast:
            self.network_graph.replay()
            neural=self.network_out
            self.graph_calls+=1
        else:
            neural=self._neural()
        correction=self.Pg@(self.coarse[self.a]@(self.Pt@other))
        self.calls[0]+=1
        self.calls[1]+=1
        z=neural+correction.to(self.dev,non_blocking=True)
        return z+.18*(r-self.A@z)/self.D

    def _setup(self,A,g,a,W):
        s=self.system
        self.a=a
        self.W.copy_(torch.from_numpy(W))
        if self.mat is None:
            self.mat=(A.indptr.copy(),A.indices.copy())
            self.A=sparse(A,self.dev)
        else:
            if not np.array_equal(A.indptr,self.mat[0]) or not np.array_equal(A.indices,self.mat[1]):
                raise ValueError('Unexpected change in time-step CSR structure')
            self.A.values().copy_(torch.from_numpy(A.data))
        self.copy_count+=1
        self.D.copy_(torch.from_numpy(A.diagonal()))
        self.D[s.nu:]+=a*s.ce*s.mv*self.mass
        if a not in self.coarse:
            matrix=tensor((self.P.T@(A@self.P)).toarray(),self.aux)
            inv=torch.linalg.inv(matrix)
            probe=torch.cos(torch.arange(len(matrix),device=self.aux,dtype=torch.float64))
            err_inv=float((matrix@(inv@probe)-probe).norm()/probe.norm())
            if not err_inv<1.e-7:raise ArithmeticError(('Galerkin',err_inv))
            self.inv_err[str(a)]=err_inv
            self.coarse[a]=inv.contiguous()
        self._context(g,a)

    @torch.inference_mode()
    def solve(self,A,U,B,Q,g,a,b,W,x,tol):
        tic=time.monotonic()
        s=self.system
        h0=(b-A@x)/W
        err=np.array([np.linalg.norm(h0[:s.nu]),np.linalg.norm(h0[s.nu:])])
        if not np.isfinite(err).all():raise FloatingPointError('nonfinite input')
        # A Picard corrector frequently already satisfies the stopping test.
        if max(err)<=tol:
            self.early+=1
            return x,dict(iterations=0,attempts=0,accepted=0,setup_s=time.monotonic()-tic)
        self._setup(A,g,a,W)
        h=tensor(h0,self.dev)
        state=tensor(x,self.dev)
        rhs=tensor(b,self.dev)
        prep=time.monotonic()-tic
        def residual(v):
            z=(rhs-self.A@v)/self.W
            norms=torch.stack([z[:s.nu].norm(),z[s.nu:].norm()]).cpu().numpy()
            if not np.isfinite(norms).all():raise FloatingPointError('nonfinite residual')
            return z,norms
        count=tries=accepted=0
        while max(err)>tol:
            if count>=1024:raise ArithmeticError(('LBR iteration cap',count,err))
            m=min(1024-count,self.restart if count<128 else max(self.restart,48))
            V=self.V[:m+1]
            Z=self.Z[:m]
            H=self.H[:m+1,:m]
            H.zero_()
            beta=float(np.hypot(*err))
            V[0].copy_(h/beta)
            for j in range(m):
                n=j+1
                Z[j].copy_(self.precondition(V[j]*self.W))
                y=(self.A@Z[j])/self.W
                basis=V[:n]
                for _ in range(2):
                    c=basis@y
                    H[:n,j].add_(c)
                    y.sub_(basis.T@c)
                hn=y.norm()
                H[n,j].copy_(hn)
                V[n].copy_(y/hn.clamp_min(1.e-25))
                # Only a tiny Hessenberg block crosses to the CPU. Use
                # longer intervals for the slow part of a large residual.
                if n!=m and (n%4 or (n%8 and n<16 and beta>30*tol)):
                    continue
                small=H[:n+1,:n].cpu().numpy()
                f=np.zeros(n+1); f[0]=beta
                coef=np.linalg.lstsq(small,f,rcond=1.e-13)[0]
                if n==m or np.linalg.norm(f-small@coef)<=tol:break
            count+=n
            state=state+Z[:n].T@tensor(coef,self.dev)
            h,err=residual(state)
            if n==m and max(err)>tol:
                tries+=1
                candidate=self.recover(h,state,V,Z,small,tol)
                if candidate is not None:
                    trial,e=residual(candidate)
                    if acceptable(err,e,tol):
                        state,h,err=candidate,trial,e
                        accepted+=1
        self.recovered+=accepted
        self.attempts+=tries
        return state.cpu().numpy(),dict(iterations=count,attempts=tries,accepted=accepted,setup_s=prep)

