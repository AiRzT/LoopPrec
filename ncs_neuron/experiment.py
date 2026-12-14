"""Single-neuron experiment on the frozen frequency-domain Looped preconditioner."""
from pathlib import Path
from dataclasses import dataclass,asdict,replace
import argparse,csv,gc,hashlib,json,math,os,sys,platform,itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'ncs_round2/gpu'),str(ROOT)]
import bench
from bench import sc,grouped,assemble,mg,now,append,graph
from realistic_3d.realistic_mpm_3d import generate_realistic_trench_case_3d as generate
from backbone import optimized
D=HERE/'results'
D.mkdir(exist_ok=True)
TOL=.003
CP=ROOT/'ncs_flume/freq_inputs/looped_f.pt'  # Frozen frequency-only file used in the GPU timing runs.
def save(file,obj):
    (D/file).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

class Gate(nn.Module):
    """One shared neuron, two features and a bias. Zero parameters recover unit gain."""
    def __init__(self,values=(0.,0.,0.)):
        super().__init__()
        self.theta=nn.Parameter(torch.tensor(values,dtype=torch.float32,device='cuda'))
    def forward(self,x):
        # x is the normalized 8-channel real representation of one coarse direction.
        # Pool-to-total energy and pressure energy fractions, centred on [-1, 1].
        energy=x.square()
        den=energy.mean().clamp_min(1.e-20)
        low=F.avg_pool3d(x,2).square().mean()/den
        pressure=energy[:,6:].mean()/(4*den)
        a=self.theta[0]+self.theta[1]*(2*low-1)+self.theta[2]*(2*pressure-1)
        gain=torch.exp2(3*torch.tanh(a))
        if getattr(self,'trace',False):
            self.readout.copy_(torch.stack([2*low-1,2*pressure-1,gain]))
        return gain
    def load(self,values):
        self.theta.copy_(torch.tensor(values,dtype=torch.float32,device='cuda'))

class ControlledCycle:
    """Keep the residual shortcut in the coarse cycle. Never rescale the fine term."""
    def __init__(self,body,gate):
        self.body=body
        self.gate=gate
        self.encode_material=body.encode_material
    def apply_vcycle(self,x,context):
        return self.body.apply_vcycle(x,context)*self.gate(x)

@dataclass(frozen=True)
class Scheme:
    mode:str='original'
    gain:str='unit'
    basis32:bool=False
    stride:int=1
    omega:float=0
    tolerance:float=TOL
    strong:str=''

def configure():
    torch.manual_seed(20261212)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    model=sc.RealisticLoopedMPM3D(base=16)
    model.load_state_dict(torch.load(CP,map_location='cpu',weights_only=True)['looped_f'],strict=True)
    return model.cuda().eval().requires_grad_(False)

def draw(seed,hard):
    g=sc.StretchedMPMGeometry3D(sc.RealisticFlume3DConfig())
    axes=(g.x_cells_1d,g.y_cells_1d,g.z_cells_1d)
    c=generate(np.random.default_rng(seed),g.cfg,*axes,hard_ood=hard,allow_uniform=False)
    c['log10k_grid']=(*axes,c['log10k'])
    return c

def get_case(seed,hard,s):
    gc.collect()
    torch.cuda.empty_cache()
    c=draw(seed,hard) if seed>=0 else bench.sample(seed)[0]
    t=now()
    stats,system=sc.build(s,c)
    fast=grouped(*system[:2])
    common=now()-t
    return c,system,fast,dict(case=str(seed),group='OOD' if hard else 'ID',grid=s,
      dof=stats['dof_free'],common_s=common)

def build(case,sysdata,fast,model,spec,params,verify=False):
    m,b,x,rhs,W,orig=sysdata
    start=now()
    gate=None
    monitor=0.
    if spec.strong:
        ix=torch.nonzero(torch.stack([b[k] for k in sc.FREE]).flatten()).ravel()
        blocks=assemble(m,b)
        if verify:
            t=now()
            bench.verify(sysdata,fast,blocks,ix)
            monitor=now()-t
        np.random.seed(3407)
        solver=mg.build(m,b,blocks,spec.strong)
        del blocks
        n=5 if spec.strong=='gmg' else 3
        def pc(r):
            val=solver(r.flatten()[ix],n,.4,.6)
            return torch.zeros_like(r).view(-1).index_copy_(0,ix,val).view_as(r)
    else:
        pre=m.precompute_batch(b)
        diag=torch.stack([pre[k] for k in ('du','dv','dw','dp')])
        del pre
        body=model if spec.mode=='original' else optimized(model,spec.mode)
        if spec.gain=='neuron':
            gate=Gate(params['theta'])
            gate.trace=params.get('trace',False)
            if gate.trace:gate.readout=torch.empty(3,device='cuda')
            body=ControlledCycle(body,gate)
        if spec.gain=='probe':
            gate=torch.ones((),device='cuda')
            body=ControlledCycle(body,lambda x:gate)
        coarse=None if spec.gain=='off' else sc.coarse_map(m,b,body,case,True)
        def pc(r):
            if coarse is None:return r/diag
            c=coarse(r)
            if spec.gain=='constant':
                c=c*params['constant']
            if spec.gain=='refined':
                c=c*params['refined']
            return r/diag+c
    def step(r):
        z=pc(r)
        az=fast(z)
        if spec.omega:
            z=z+spec.omega*((r-az)/diag)
            az=fast(z)
        return z,az/W
    def local(r):
        z=r/diag
        return z,fast(z)/W
    main=graph(step,x,True)
    main.owner=step  # retain every input buffer referenced by the captured kernels
    if not spec.strong:
        main.diagonal=diag  # same tensor for fine-branch recovery at restart
    other=graph(local,x,True) if spec.stride>1 else None
    if other is not None:other.owner=local
    return (main,other),gate,now()-start-monitor

def solve(sysdata,actions,spec,limit=800,restart=160,*,restart_hook=None):
    """Same two-pass FGMRES as round 2, with optional complex64 basis and true checks."""
    m,b,x,rhs,W,apply=sysdata
    start=now()
    main,other=actions
    total=calls=0
    history=[]
    def check(z):
        r=(rhs-apply(z))/W
        eu,eq=float(r[:3].norm()),float(r[3].norm())
        if not (np.isfinite(eu) and np.isfinite(eq)):
            raise ArithmeticError((total,eu,eq))
        history.append([total,eu,eq])
        return r,max(eu,eq)
    r,err=check(x)
    d=torch.complex64 if spec.basis32 else torch.complex128
    cap=min(limit,restart)
    V=torch.empty((cap+1,x.numel()),device='cuda',dtype=d)
    Z=torch.empty((cap,x.numel()),device='cuda',dtype=x.dtype)
    while total<limit and err>spec.tolerance:
        beta=r.norm()
        V[0]=r.flatten()/beta
        steps=min(limit-total,cap)
        H=torch.zeros((steps+1,steps),device='cuda',dtype=d)
        for j in range(steps):
            active=(total%spec.stride)==0
            total+=1
            calls+=int(active and not spec.strong)
            dz,wd=(main if active else other)(V[j].view_as(x).to(x.dtype)*W)
            Z[j]=dz.flatten()
            w=wd.flatten().to(d)
            v=V[:j+1]
            for _ in range(2):
                h=(v@w.conj()).conj()
                H[:j+1,j]+=h
                w-=v.T@h
            hn=w.norm()
            H[j+1,j]=hn
            V[j+1]=w/hn.clamp_min(1e-20)
            k=j+1
            if k%4 and k!=steps:
                continue
            small=H[:k+1,:k].cpu().numpy().astype(np.complex128,copy=False)
            e=np.zeros(k+1,dtype=np.complex128)
            e[0]=float(beta)
            y=np.linalg.lstsq(small,e,rcond=1e-13)[0]
            if k!=steps and np.linalg.norm(e-small@y)>1.42*spec.tolerance:
                continue
            trial=x+(Z[:k].T@torch.as_tensor(y,device='cuda',dtype=x.dtype)).view_as(x)
            r,err=check(trial)
            if err<=spec.tolerance or k==steps:
                if (restart_hook is not None and k==restart and total<limit
                        and err>spec.tolerance):
                    update=restart_hook(total,trial,r,V[:k+1],Z[:k],small)
                    if update is not None:
                        trial,r,eu,eq=update
                        err=max(eu,eq)
                        history.append([total,eu,eq])
                x=trial
                break
    dt=now()-start
    _,eu,eq=history[-1]
    return x,dict(steps=total,calls=calls,eps_u=eu,eps_q=eq,passed=int(err<=spec.tolerance),
           solve_s=dt,peak_GiB=torch.cuda.max_memory_allocated()/2**30,history=json.dumps(history))

def compare_implementations(model,case,sysdata):
    m,b,x,*_=sysdata
    ref=sc.coarse_map(m,b,model,case,True)
    q=Gate()
    assert sum(p.numel() for p in q.parameters())==3
    checks={}
    for name,body in [('unit_neuron',ControlledCycle(model,q))]+[(mode,optimized(model,mode)) for mode in ('cache','fast','mixed')]:
        other=sc.coarse_map(m,b,body,case,True)
        vals=[]
        for _ in range(4):
            a=torch.randn_like(x)
            z=ref(a)
            y=other(a)
            vals.append(float((y-z).norm()/z.norm()))
        checks[name]=vals
        assert all(v<(.12 if name=='mixed' else 2.e-5) for v in vals),checks
    print('one-step checks',checks,flush=True)
    save('equivalence.json',checks)

def specs(params):
    result=dict(base=Scheme(),constant=Scheme(gain='refined'),neuron=Scheme(gain='neuron'),
        jacobi=Scheme(gain='off'),
        cache=Scheme('cache'),layout=Scheme('fast'),mixed=Scheme('mixed'),fast=Scheme(basis32=True),
        skip=Scheme(stride=2),smooth=Scheme(omega=.18),
        accelerated_unit=replace(Scheme(**params['combo']),gain='unit'),
        accelerated_gate=replace(Scheme(**params['combo']),gain='neuron'),
        accelerated_fixed=replace(Scheme(**params['combo']),gain='refined'),
        combo=Scheme(**params['combo']),precise=Scheme(**params['precise']),
        base_strict=Scheme(tolerance=params['precise']['tolerance']),
        amg=Scheme(strong='amg'),gmg=Scheme(strong='gmg'))
    for name in ('accelerated_unit','accelerated_gate','accelerated_fixed'):
        spec=result[name]
        if spec.gain=='refined' and params['refined']==params['constant']:
            spec=replace(spec,gain='constant')
        if spec==result['combo']:del result[name]
    return result

def one(spec,model,case,sysdata,fast,params,reps,restart,cap,verify=False):
    torch.cuda.reset_peak_memory_stats()
    ops,gate,setup=build(case,sysdata,fast,model,spec,params,verify)
    solve(sysdata,ops,spec,4,restart)
    rows=[]
    first=None
    for i in range(1,reps+1):
        x,row=solve(sysdata,ops,spec,cap,restart)
        rows.append(dict(rep=i,setup_s=setup,**row))
        if i==1:first=x
        del x
    return first,rows

