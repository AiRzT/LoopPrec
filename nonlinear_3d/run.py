"""Independent online trajectories, alternating method order from wave to wave."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
from solver import *
import argparse, csv,subprocess,scipy
class Track:
    def __init__(self,s,method,tol):
        self.s=s
        self.solver=u=Solver(s,method,tol)
        g=s.geom
        self.p=tensor(np.zeros(g.n_mp))
        self.d=self.p.clone()
        self.rate=self.p.clone()
        self.h1=self.p.clone()
        self.h2=self.p.clone()
        self.x=tensor(np.zeros(s.ndof))
        self.xold=self.x.clone()
        self.sig=tensor(s.sig)
        self.conn=tensor(g.conn.ravel(),torch.long)
        self.N,self.gx,self.gy,self.gz=[tensor(v) for v in (g.N,g.dN_dx,g.dN_dy,g.dN_dz)]
        self.act=tensor(s.active,torch.bool)
        self.qfree=tensor(np.flatnonzero(s.qf),torch.long)
        self.vol=tensor(s.data['vol_mp'])
        self.field=tensor(np.zeros(g.n_nodes*4))
        self.source=tensor(s.cp*s.dt*s.sig/s.spec.p0_pa)
        self.kgraph,self.mp=capture(self.kinematics)
        self.store=[]
        self.rows=[]
        self.elapsed=0.
    def kinematics(self):
        s=self.s
        c=s.cfg
        f=self.field.view(4,-1)[:,self.conn].view(4,-1,8)
        q=(self.N*f[3]).sum(-1)
        ux,vx,wx=(f[:3]*self.gx).sum(-1)
        uy,vy,wy=(f[:3]*self.gy).sum(-1)
        uz,vz,wz=(f[:3]*self.gz).sum(-1)
        e=ux+vy+wz
        t=e/3.
        mag2=2.*((ux-t).square()+(vy-t).square()+(wz-t).square())+(uy+vx).square()+(uz+wx).square()+(vz+wy).square()
        eff=torch.maximum(.25*self.sig,self.sig-.45*(s.spec.p0_pa*q).clamp_min(0.))
        ratio2=(s.spec.p0_pa*self.solver.g/eff).square()*mag2
        rate=(c.csr_rate/s.spec.period)*ratio2/(c.csr_half+ratio2)*(c.max_damage_ru-self.p)
        return s.cp*q+s.ce*e,torch.where(self.act,rate,0.)
    def step(self,k):
        tic=tick()
        s=self.s
        u=self.solver
        if k==2:u.set_bdf(1.5)
        lift,bu,amp=load(s,k)
        F=s.stages_for(1. if k==1 else 1.5)[0]
        dest=tensor(F@lift)
        b0=tensor(bu)
        self.field[-s.geom.n_nodes:].copy_(tensor(lift))
        hist=self.h1 if k==1 else 2*self.h1-.5*self.h2
        x=2*self.x-self.xold
        rr=self.rate
        before=u.steps
        t0=u.solve_s
        m0=0.
        for j in range(1,14):
            self.p.copy_(self.d+.5*s.dt*(self.rate+rr))
            u.g.copy_(1.-s.cfg.softening_alpha*self.p)
            vals=self.vol*(hist+self.source*rr)
            rhs=torch.zeros_like(dest).scatter_add_(0,self.conn,(vals[:,None]*self.N).ravel())-dest
            b=torch.cat((b0,rhs.index_select(0,self.qfree)))
            x,err=u.solve(b,x)
            m0=max(m0,*err)
            self.field.index_copy_(0,u.free,x)
            self.kgraph.replay()
            hn,rn=self.mp
            delta=rn-rr
            dr=s.dt*delta.abs().max()
            db=torch.zeros_like(dest).scatter_add_(0,self.conn,((self.vol*self.source*delta)[:,None]*self.N).ravel())
            eq=(db.index_select(0,self.qfree)/u.W[s.nu:]).norm()
            deficit,change=torch.stack([dr,eq]).cpu().tolist()
            if not np.isfinite([deficit,change]).all():raise ArithmeticError('constitutive update')
            if deficit<=1.e-7 and change<=u.tol:break
            rr=rn.clone()
        else:raise ArithmeticError((k,deficit,change))
        self.h2,self.h1=self.h1,hn.clone()
        self.rate=rr.clone()
        self.d.copy_(self.p)
        self.xold,self.x=self.x,x
        self.store.append((x.cpu().numpy(),self.d.cpu().numpy(),self.rate.cpu().numpy()))
        elapsed=tick()-tic
        self.elapsed+=elapsed
        self.rows.append(dict(step=k,t=k*s.dt,amplitude=amp,picard=j,iterations=u.steps-before,
            max_linear=m0,ru=err[0],rp=err[1],rate_dt=deficit,source_residual_bound=change+err[1],
            solve_s=u.solve_s-t0,seconds=elapsed,total_s=self.elapsed))
    def stats(self):
        u=self.solver
        return dict(elapsed=self.elapsed,solver_s=u.solve_s,nsolve=u.nsolve,nonzero=u.nactive,
            iterations=u.steps,maxiter=u.maxiter,max_linear=u.max_linear,neural=u.neural_calls,
            coarse=u.nc,coarse_error=u.inv_error,weights=u.weights_sha,nnz=u.nnz)
    def dump(self,folder):
        name=self.solver.method
        with (folder/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)
        np.savez(folder/(name+'.npz'),**{k:np.stack(vals) for k,vals in zip(('x','d','rate'),zip(*self.store))})
def gpu():
    return subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,power.draw,clocks.sm,temperature.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip()
@torch.no_grad()
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('out')
    pa.add_argument('--methods',nargs='+',default=['base','loop','gmg'],choices=['base','loop','gmg'])
    pa.add_argument('--grid',type=int,nargs=3,default=[32,8,16])
    pa.add_argument('--spw',type=int,default=16)
    pa.add_argument('--steps',type=int,default=1024)
    pa.add_argument('--tol',type=float,default=1e-6)
    a=pa.parse_args()
    path=here/a.out
    path.mkdir(exist_ok=False,parents=True)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    t0=tick()
    s=Problem(*a.grid,spw=a.spw)
    for bdf in (1.,1.5):s.stages_for(bdf)
    common=tick()-t0
    data=dict(nx=a.grid[0],ny=a.grid[1],nz=a.grid[2],spw=a.spw,steps=a.steps,methods=a.methods,tol=a.tol,
      torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),numpy=np.__version__,scipy=scipy.__version__,
      nu=s.nu,ndof=s.ndof,kref=s.kref,cp=s.cp,ce=s.ce,active_mp=int(s.active.sum()),dt=s.dt,common=common,
      kmax=float(max(s.data['kr_mp'][s.active])*s.kref),kmin=float(min(s.data['kr_mp'][s.active])*s.kref),
      setup={},stats={},gpu_samples=[])
    print(data,flush=True)
    tracks={}
    for name in a.methods:
        ts=tick()
        tracks[name]=Track(s,name,a.tol)
        data['setup'][name]=tick()-ts
        print('setup',name,data['setup'][name],flush=True)
    for j,st in enumerate(range(1,a.steps+1,a.spw)):
        seq=a.methods[j%len(a.methods):]+a.methods[:j%len(a.methods)]
        en=min(st+a.spw-1,a.steps)
        if j%4==0:
            data['gpu_samples'].append([j,gpu()])
        for name in seq:
            tr=tracks[name]
            for k in range(st,en+1):
                tr.step(k)
            data['stats'][name]=tr.stats()
            print(j+1,name,en,'its',tr.solver.steps,'solves',tr.solver.nsolve,'s',round(tr.elapsed,3),'peak D',round(float(tr.d.max()),5),flush=True)
        data['completed']=en
        (path/'meta.json').write_text(json.dumps(data,indent=2))
    for tr in tracks.values():tr.dump(path)
    print('DONE',data['stats'],flush=True)
if __name__=='__main__':main()
