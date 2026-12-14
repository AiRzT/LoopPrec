"""High precision LBR. Keep FP64 states, FP32 search columns and true FP64 restarts."""
from pathlib import Path
import sys, gc, json, argparse, time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ncs_neuron'))
import experiment as ex
from recovery import Recovery, combine, project, acceptable
from operator_h8 import Grid, gpu, check, kernel, validate

def transfer(a,b):
    mats=[]
    for f,c in zip(a.axes,b.axes):
        P=np.stack([np.interp(f,c,col) for col in np.eye(len(c))],1)
        mats.append(gpu(P.astype(np.complex64)))
    def move(x,down):
        for j in range(3):
            axis=-1-j if down else j-3
            M=mats[-axis-1]
            x=(x.transpose(axis,-1) @ (M if down else M.T)).transpose(axis,-1)
        return x.contiguous().mul_(b.mask if down else a.mask)
    return move


class Hierarchy:
    """Add intermediate rediscretized H8 grids between the two original levels."""
    def __init__(self,net,case,g,refine,style):
        self.g=g
        self.levels=[g]
        s=g.s
        if style not in ('direct','packed'):
            while s>2:
                s=(s+1)//2
                self.levels.append(Grid(case,s,refine,keep=False))
        self.maps=[transfer(a,b) for a,b in zip(self.levels,self.levels[1:])]
        cm=self.levels[-1]
        b=dict(zip(ex.sc.FREE,cm.mask.unbind(0)))
        self.loop=ex.sc.coarse_map(cm,b,ex.optimized(net,'mixed'),case,True)
        self.style=style

    def cycle(self,r,j):
        level=self.levels[j]
        if j==len(self.maps):
            return self.loop(r)*.25 + r/level.diag
        move=self.maps[j]
        if self.style=='add':
            c=self.cycle(move(r,True),j+1)
            return move(c,False).mul_(.8).addcdiv_(r,level.diag)
        z=(r/level.diag).mul_(.27)
        for _ in range(2):
            z.addcdiv_(r-level(z),level.diag,value=.27)
        c=self.cycle(move(r-level(z),True),j+1)
        z.add_(move(c,False),alpha=.85)
        for _ in range(3):
            z.addcdiv_(r-level(z),level.diag,value=.27)
        return z

    def step(self,v):
        g=self.g
        r=v*g.W
        z=r/g.diag
        if self.maps:
            c=self.cycle(self.maps[0](r,True),1)
            z.add_(self.maps[0](c,False),alpha=1.)
        else:
            z.add_(self.loop(r),alpha=.25)
        z.addcdiv_(r-g(z),g.diag,value=.18)
        return z,g(z).div_(g.W)


class Packed:
    """Store nonlinear outputs on the training grid. Rebuild any Zc without replaying the net."""
    def __init__(self,V,pc):
        self.V,self.pc=V,pc
        self.coarse=torch.empty(len(V)-1,4*20*12*40,device=V.device,dtype=V.dtype)

    def __len__(self):
        return len(self.coarse)

    def __getitem__(self,sl):
        assert isinstance(sl,slice) and sl.start is None and sl.step is None
        if sl.stop==len(self):
            return self
        obj=object.__new__(Packed)
        obj.V,obj.pc,obj.coarse=self.V,self.pc,self.coarse[sl]
        return obj

    def apply(self,r,c):
        g=self.pc.g
        z=r/g.diag
        z.add_(self.pc.loop.prolong(c),alpha=.25)
        z.addcdiv_(r-g(z),g.diag,value=.18)
        return z

    def image(self,j):
        g=self.pc.g
        r=self.V[j].view(g.shape)*g.W
        c=self.pc.loop.encode(r)
        self.coarse[j]=c.flatten()
        z=self.apply(r,c)
        del r
        return g(z).div_(g.W)

    def reconstruct(self,y):
        g=self.pc.g
        a=torch.as_tensor(y,device=self.V.device,dtype=self.V.dtype)
        c=(self.coarse[:len(y)].T@a).view(4,1,20,12,40)
        r=(self.V[:len(y)].T@a).view(g.shape).mul_(g.W)
        return self.apply(r,c)


def arnoldi(h,V,Z,pc,tol):
    """Two Gram-Schmidt passes. Optional pinned host storage of the solution columns."""
    beta=h.norm()
    V[0]=h.flatten()/beta
    H=torch.zeros((len(V),len(Z)),device=h.device,dtype=h.dtype)
    for j in range(len(Z)):
        if isinstance(Z,Packed):
            w=Z.image(j)
        else:
            dz,w=pc.step(V[j].view_as(h))
            Z[j].copy_(dz.flatten(),non_blocking=True)
            del dz
        w=w.flatten()
        v=V[:j+1]
        for _ in range(2):
            a=project(v,w)
            H[:j+1,j]+=a
            w-=v.T@a
        hn=w.norm()
        H[j+1,j]=hn
        V[j+1]=w/hn.clamp_min(1e-24)
        del w
        k=j+1
        if k%4 and k!=len(Z):
            continue
        small=H[:k+1,:k].cpu().numpy().astype(np.complex128)
        e=np.zeros(k+1,np.complex128)
        e[0]=float(beta)
        y=np.linalg.lstsq(small,e,rcond=1e-12)[0]
        if k==len(Z) or np.linalg.norm(e-small@y)<tol:
            return k,small,y


def run(pc,mode,restart,cap,tol,offload,verbose=False,initial=None):
    g=pc.g
    spec=ex.Scheme(mode='mixed',gain='refined',basis32=True,omega=.18,tolerance=tol)
    hook=Recovery((None,{'me_num':g.ce},None,None,g.W,None),g,g.diag,spec,mode) if mode!='fixed' else None
    for L in pc.levels:
        L.count=[0,0]
    torch.cuda.reset_peak_memory_stats()
    t=ex.now()
    x=g.initial() if initial is None else initial
    h,norms=g.residual(x)
    V=torch.empty(restart+1,h.numel(),dtype=h.dtype,device='cuda')
    Z=Packed(V,pc) if pc.style=='packed' else torch.empty(
        restart,h.numel(),dtype=h.dtype,device='cpu' if offload else 'cuda',pin_memory=offload)
    steps=0
    history=[[0,*norms]]
    events=[]
    while steps<cap and max(norms)>tol:
        carry=mode in ('carry','lbr_carry')
        if carry:
            start_x,start_h=x.clone(),h
        m=min(cap-steps,restart)
        k,H,y=arnoldi(h,V[:m+1],Z[:m],pc,tol)
        steps+=k
        x.add_(combine(Z[:k],y,h))
        del h
        h,norms=g.residual(x)
        history.append([steps,*norms])
        if hook and k==restart and steps<cap and max(norms)>tol:
            start=ex.now()
            ev=dict(step=steps,before=norms,accepted=False)
            candidate=hook.propose(x,h,V,Z,H,ev)
            if candidate is not None:
                rh,n=g.residual(candidate)
                ev.update(candidate=n,accepted=acceptable(norms,n,tol))
                if ev['accepted']:
                    x,h,norms=candidate,rh,n
                    history.append([steps,*n])
                del candidate,rh
            ev['seconds']=ex.now()-start
            events.append(ev)
        if carry:
            hook.previous=((x-start_x).to(h.dtype),start_h-h)
            del start_x,start_h
        if verbose:
            print(steps,'%.4g %.4g'%tuple(norms),round(ex.now()-t,3),
                  round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
    elapsed=ex.now()-t
    return x,dict(method=mode,style=pc.style,tol=tol,steps=steps,cap=cap,restart=restart,
        z_host=offload,solve_s=elapsed,passed=max(norms)<=tol,u=norms[0],q=norms[1],
        peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        ops=[(g.s,*g.count) for g in pc.levels],attempts=len(events),
        accepted=sum(e['accepted'] for e in events),events=events,history=history)


def save(path,d):
    path.with_suffix('.tmp').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    path.with_suffix('.tmp').replace(path)


def samples(g,x):
    # A fixed physical lattice, common across refinements. Exclude all cells
    # touching inactive nodes when making inter-grid comparisons.
    from scipy.interpolate import RegularGridInterpolator as RGI
    X=np.linspace(-1.58,1.58,81)
    Y=np.linspace(-.58,.58,31)
    Z=np.linspace(.01,.57,37)
    axes=g.axes[::-1]
    pts=np.stack(np.meshgrid(Z,Y,X,indexing='ij'),axis=-1)
    active=RGI(axes,g.info['active_node'].reshape(g.shape[-3:]).astype(float))(pts)>.999999
    q=np.stack([RGI(axes,a)(pts) for a in x])
    return dict(x=X,y=Y,z=Z,active=active,field=q)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--scales',nargs='+',type=int,default=[4,7])
    parser.add_argument('--cases',nargs='+',type=int,default=[-1,-2])
    parser.add_argument('--modes',nargs='+',default=['fixed','lbr'])
    parser.add_argument('--styles',nargs='+',default=['cycle'])
    parser.add_argument('--restart',type=int,default=24)
    parser.add_argument('--cap',type=int,default=2000)
    parser.add_argument('--tol',type=float,default=1e-8)
    parser.add_argument('--reps',type=int,default=1)
    parser.add_argument('--offload',action='store_true')
    parser.add_argument('--original-surface',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--verbose',action='store_true')
    parser.add_argument('--validate',action='store_true')
    parser.add_argument('--save-field',action='store_true')
    opt=parser.parse_args()
    out=opt.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(5 if opt.offload else 1)
    net=ex.configure()
    kernel()
    save(out/'environment.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        cuda=torch.version.cuda,numpy=np.__version__,cmd=sys.argv,
        weights_sha256=ex.hashlib.sha256(ex.CP.read_bytes()).hexdigest()))
    if opt.validate:
        save(out/'kernel.json',validate(ex.bench.sample(-2)[0],ex.sc))
    for s in opt.scales:
        for seed in opt.cases:
            gc.collect()
            torch.cuda.empty_cache()
            case=ex.bench.sample(seed)[0] if seed<0 else ex.draw(seed,seed%2==1)
            print('build',s,seed,flush=True)
            t=ex.now()
            g=Grid(case,s,not opt.original_surface)
            g.stats.update(common_s=ex.now()-t,seed=seed)
            print(g.stats,flush=True)
            for style in opt.styles:
                t=ex.now()
                pc=Hierarchy(net,case,g,not opt.original_surface,style)
                setup=ex.now()-t
                run(pc,'fixed',min(4,opt.restart),4,opt.tol,False)
                rng=np.random.default_rng(763+seed+s)
                for rep in range(1,opt.reps+1):
                    for order,mode in enumerate(rng.permutation(opt.modes)):
                        name=f'g{s}_case{seed}_{style}_{mode}_r{rep}'
                        print('start',name,flush=True)
                        x,row=run(pc,mode,opt.restart,opt.cap,opt.tol,opt.offload,opt.verbose)
                        row.update(**g.stats,setup_s=setup,rep=rep,order=order)
                        print(name,'iterations',row['steps'],'time',round(row['solve_s'],3),
                             'res',row['u'],row['q'],'accepted',row['accepted'],row['attempts'],
                             'GiB',round(row['peak_GiB'],2),flush=True)
                        save(out/(name+'.json'),row)
                        if rep==1 and opt.verify:
                            field=x[:,0].cpu().numpy()
                            audit=check(g.cfg,g.axes,g.info,field,threads=5)
                            row['audit']=audit
                            row['cpu_pass']=max(audit['fp64_u'],audit['fp64_q'])<=opt.tol
                            print('independent',name,audit,flush=True)
                            if mode=='lbr':
                                np.savez_compressed(out/(name+'.npz'),**samples(g,field))
                                if opt.save_field:
                                    with (out/(name+'.npy')).open('xb') as f:
                                        np.save(f,field)
                            del field
                            save(out/(name+'.json'),row)
                        del x
                del pc
            del g
    print('complete',flush=True)

if __name__=='__main__':
    main()

