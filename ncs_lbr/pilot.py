"""Original frozen preconditioner, per-particle residual and restart ablations."""
from pathlib import Path
import sys, copy, gc, json, argparse
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ncs_neuron'))
import experiment as ex
from recovery import Recovery, acceptable, project, combine, minimax
from double_check import check

class Tiled(ex.sc.BatchedRealisticMPM3D):
    tile = 2**21

    def apply_operator(self,u,v,w,q,batch):
        if self.n_mp <= self.tile:
            return super().apply_operator(u,v,w,q,batch)
        part = copy.copy(self)
        part._buffers = self._buffers.copy()
        out = torch.zeros((4,*u.shape),dtype=u.dtype,device=u.device)
        for begin in range(0,self.n_mp,self.tile):
            sl = slice(begin,begin+self.tile)
            for k in ('conn','N','gx','gy','gz'):
                setattr(part,k,getattr(self,k)[sl])
            b = dict(batch,vol_mp=batch['vol_mp'][:,sl],kr_mp=batch['kr_mp'][:,sl])
            if begin:
                for k in ('pen_conn','pen_N','pen_w'):
                    b[k] = b[k][:,:0]
            for dest,src in zip(out,super(Tiled,part).apply_operator(u,v,w,q,b)):
                dest.add_(src)
        return out.unbind(0)


def setup(net,seed,s):
    case = ex.bench.sample(seed)[0] if seed<0 else ex.draw(seed,seed%2==1)
    t = ex.now()
    stats, system = ex.sc.build(s,case,mpm_cls=Tiled)
    fast = ex.grouped(*system[:2])
    stats['common_s'] = ex.now()-t
    params=json.loads((ex.D/'final.json').read_text())
    spec=ex.replace(ex.Scheme(**params['precise']),gain='refined')
    actions,_,stats['setup_s']=ex.build(case,system,fast,net,spec,params)
    return case, stats, system, fast, actions, spec


def test(net):
    case,stats,system,fast,actions,spec = setup(net,-2,1)
    m,b,x,_,W,ref = system
    hook = Recovery(system,fast,actions[0].diagonal,spec)
    mask = torch.stack([b[k] for k in ex.sc.FREE])
    m.tile = 8192
    H = {}
    def rel(a,b):
        return float((a-b).norm()/b.norm())
    V = torch.stack([(torch.randn_like(x)*mask).flatten() for _ in range(7)])
    v = V[0].view_as(x)
    original = torch.stack(ex.sc.BatchedRealisticMPM3D.apply_operator(m,*v,b))*mask
    H['tile'] = [rel(a,z) for a,z in zip(ref(v),original)]
    assert max(H['tile']) < 3e-6, H
    pairs = [hook.branch(a.view_as(x)) for a in V]
    U,L = (torch.stack([z.flatten() for z in group]) for group in zip(*pairs))
    c = torch.randn(7,device='cuda',dtype=x.dtype)
    H['recover'] = rel(hook.branch(combine(V,c,x))[0],combine(U,c,x))
    H['adjoint'] = []
    for sl in (slice(3),slice(3,4),slice(4)):
        h = torch.zeros_like(x)
        h[sl] = v[sl]
        H['adjoint'].append(rel(project(V,hook.adjoint(h)),project(L,h)))
    assert max(H['adjoint']+[H['recover']]) < 1e-4,H
    assert acceptable([1,.002],[.9,.003],.004)
    assert not acceptable([1,.002],[.9,.005],.004)
    assert not acceptable([1,.002],[1,.001],.004)
    assert not acceptable([1,.002],[.5,float('nan')],.004)
    assert not hook.directions(torch.zeros_like(x),V,V[:-1],np.eye(7,6))[1]
    H['images']=[]
    def inspect(it,y,h,V,Z,small):
        u,cols=hook.directions(h,V,Z,small)
        for image,w,p in cols:
            H['images'].append(rel(fast(w*u+combine(Z,p,x))/W,image))
        return hook(it,y,h,V,Z,small)
    _,row = ex.solve(system,actions,spec,12,8,restart_hook=inspect)
    assert len(H['images'])==2 and max(H['images'])<.02,H
    H['event']=hook.events[0]
    assert H['event']['gap']<1e-6,H
    print('CHECK',H,flush=True)
    return H


@torch.inference_mode()
def main():
    a = argparse.ArgumentParser()
    a.add_argument('--out',type=Path,default=HERE/'results'/'pilot')
    a.add_argument('--scales',nargs='+',type=int,default=[4,5,7])
    a.add_argument('--cases',nargs='+',type=int,default=[-1,-2])
    a.add_argument('--modes',nargs='+',default=['fixed','lbr'])
    a.add_argument('--reps',type=int,default=3)
    a.add_argument('--check',action='store_true')
    a.add_argument('--verify',action='store_true')
    opt = a.parse_args()
    opt.out.mkdir(parents=True,exist_ok=False)
    net=ex.configure()
    if opt.check:
        (opt.out/'tests.json').write_text(json.dumps(test(net),indent=2))
    for s in opt.scales:
        for seed in opt.cases:
            gc.collect()
            torch.cuda.empty_cache()
            print('build',s,seed,flush=True)
            case,stats,system,fast,actions,spec = setup(net,seed,s)
            print(stats,flush=True)
            ex.solve(system,actions,spec,4,40)
            solutions={}
            rng=np.random.default_rng(492+s+seed)
            for rep in range(1,opt.reps+1):
                for order,name in enumerate(rng.permutation(opt.modes)):
                    torch.cuda.reset_peak_memory_stats()
                    hook = None if name=='fixed' else Recovery(system,fast,actions[0].diagonal,spec,name)
                    x,row=ex.solve(system,actions,spec,1600,40,restart_hook=hook)
                    events=[] if hook is None else hook.events
                    acc=sum(ev['accepted'] for ev in events)
                    ncheck=len(json.loads(row['history']))-acc+(hook.true_calls if hook else 0)
                    ex.append(opt.out/'solves.csv',dict(seed=seed,scale=s,method=name,rep=rep,
                        order=order,**stats,**row,tol=spec.tolerance,restart=40,accepted=acc,
                        attempts=len(events),fast_calls=2*row['steps']+(hook.fast_calls if hook else 0),
                        true_calls=ncheck,events=json.dumps(events)))
                    if rep==1 and opt.verify:
                        solutions[name]=x.squeeze(1).cpu().numpy()
                    print(s,seed,name,rep,row['steps'],round(row['solve_s'],4),row['eps_u'],
                          row['eps_q'],acc,len(events),round(row['peak_GiB'],3),flush=True)
                    del hook,x
            del system,fast,actions
            if solutions:
                audit=check(case,s,solutions)
                print('audit',audit,flush=True)
                for name,d in audit.items():
                    ex.append(opt.out/'audit.csv',dict(seed=seed,scale=s,method=name,**d))
    print('complete',flush=True)

if __name__=='__main__':
    main()

