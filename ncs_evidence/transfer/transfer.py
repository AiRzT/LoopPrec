"""CPU-only transfer of the frozen frequency checkpoint to three 3-D Q1 problems."""
import os,sys
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
from pathlib import Path
import argparse,csv,hashlib,json,platform,time
import numpy as np
import scipy,scipy.sparse as sp
from scipy.sparse.linalg import spilu,splu
import torch,pyamg
from threadpoolctl import threadpool_limits,threadpool_info
from equations import Q1,System,PHYSICS,MATERIALS,LOADS,GRID,DT,NU,TABS,norm

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
from realistic_3d.realistic_models_3d import RealisticLoopedMPM3D
from looped_mpm.models import DISP_SCALE
WEIGHT=ROOT/'realistic_3d/results/realistic_3d_checkpoints.pt'
TAU=.003
STRICT=1.e-8
M=40
LIMIT=256
BUDGETS=(1,4,8,20,40,64,128,160,192,256)
METHODS=('fg_jac','fg_jac2','fg_jac3','fg_ilu','fg_amg','fg_net','fg_add','fg_hybrid',
         'raw_net','raw_damped','raw_jac','raw_jac025')
CALIBRATION=('fg_jac','fg_add','fg_add1','fg_add4','fg_net')
now=time.perf_counter

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load_network():
    net=RealisticLoopedMPM3D(base=16)
    net.load_state_dict(torch.load(WEIGHT,map_location='cpu',weights_only=True)['looped_f'])
    return net.eval().requires_grad_(False)

def static(s):
    # All 13 channels follow the source encoding, with the physics-specific analogue below.
    n=s.m.n
    x,y,z=s.m.xyz
    v=np.zeros((13,n),np.float32)
    coeff=s.k if s.scalar else s.E
    v[0]=np.tanh(s.m.nodal(np.log10(coeff))/1.8)
    v[1]=1.
    if s.mechanical: v[2]=~s.m.fixed
    if s.scalar: v[3,s.s]=1.
    v[5:8]=np.array([2*x-1,2*y-1,z])
    v[8:10]=np.tanh(np.log10(1e-8)/3.)
    if s.kind=='thermoelasticity':
        v[8]=np.tanh(np.log10(s.m.nodal(s.c)/DT)/3.)
        v[9]=np.tanh(np.log10(s.m.nodal(s.beta)*TABS/DT)/3.)
    dd=np.ones(n)
    if s.scalar: dd[s.s]=s.diag[s.n_u:]
    else: dd[~s.m.fixed]=s.diag[:s.n_u].reshape(3,-1).mean(axis=0)
    ll=np.log10(dd)
    v[12]=np.tanh((ll-ll.mean())/2.)
    return torch.from_numpy(v.reshape(1,13,*s.m.shape))

class Projection:
    def __init__(self,s,net):
        self.s=s
        self.net=net
        self.gates=net.encode_material(static(s))
        self.pack=np.zeros((8,s.m.n),np.float32)
        self.ind=(2*(s.index//s.m.n))*s.m.n+(s.index%s.m.n)
        self.factor=np.where(s.index<3*s.m.n,DISP_SCALE,1.)
        self.x=torch.from_numpy(self.pack.reshape(1,8,*s.m.shape))
    def __call__(self,r):
        self.pack.ravel()[self.ind]=r*self.factor
        rms=self.x.square().mean().sqrt().clamp_min(1e-20)
        step=rms*self.net.apply_vcycle(self.x/rms,self.gates)
        return step.numpy().ravel()[self.ind]/self.factor


def prepare(s,net,mode):
    diag=s.diag
    if mode=='fg_jac':return lambda r:r/diag
    if mode=='raw_jac':return lambda r:(2./3.)*r/diag
    if mode=='raw_jac025':return lambda r:.25*r/diag
    if mode in ('fg_jac2','fg_jac3','fg_hybrid'):
        # Single-level J-N-J using the frozen Biot hybrid recipe
        # hints_comparison/fg/configs1.json: omega=.4, alpha=1, cumulative.
        network=Projection(s,net) if mode=='fg_hybrid' else None
        def smooth(r):
            z=.4*r/diag
            q=(r-s.A@z)/diag
            if mode=='fg_jac2':return z+.4*q
            z+=network(q) if network is not None else .4*q
            return z+.4*(r-s.A@z)/diag
        return smooth
    if mode=='fg_ilu':
        return spilu(s.A.tocsc(),drop_tol=1.e-4,fill_factor=8.).solve
    if mode=='fg_amg':
        np.random.seed(20261214)
        ops=[]
        if s.mechanical:
            ops.append(pyamg.smoothed_aggregation_solver(s.K,B=s.rigid,symmetry='symmetric',
                    max_coarse=40,coarse_solver='splu').aspreconditioner(cycle='V'))
        if s.scalar:
            ops.append(pyamg.smoothed_aggregation_solver(s.L,symmetry='symmetric',
                    max_coarse=40,coarse_solver='splu').aspreconditioner(cycle='V'))
        # Use a block-diagonal preconditioner for the two-field problem.
        return lambda r:np.concatenate([op@r[sl] for op,sl in zip(ops,s.blocks)])
    apply=Projection(s,net)
    if mode in ('fg_net','raw_net'):return lambda r:apply(r/diag)
    if mode=='raw_damped':return lambda r:.25*apply(r/diag)
    gain={'fg_add':.25,'fg_add1':1.,'fg_add4':4.}[mode]
    def hybrid(r):
        z=r/diag
        return z+gain*apply(z)
    return hybrid

def residual(s,h,w):
    return max(norm(h[sl])/w[sl.start] for sl in s.blocks)

def run(s,b,net,mode,limit,strict=STRICT):
    A=s.A
    w=s.scales(b)
    t0=now()
    pc=prepare(s,net,mode)
    setup=now()-t0
    t0=now()
    x=np.zeros_like(b)
    r=b.copy()
    records=[]
    mv=0
    passed=False
    def record(i,x,r):
        nonlocal passed
        val=residual(s,r,w)
        if not np.isfinite(val) or val>=1.e6:status='diverged'
        elif val<=strict:status='strict'
        elif val<=TAU:status='pass'
        else:status='above'
        save=(i in BUDGETS or i==limit or status in ('diverged','strict') or
              (not passed and val<=TAU))
        if save:
            elapsed=now()-t0
            records.append((dict(step=i,matvecs=mv,residual=val,status=status,setup_s=setup,
                            solve_s=elapsed,total_s=elapsed+setup,
                            net_calls=i if mode in ('fg_net','fg_hybrid','raw_net','raw_damped') or mode.startswith('fg_add') else 0),x.copy()))
        if val<=TAU:passed=True
        return status in ('diverged','strict') or i==limit
    if mode.startswith('raw_'):
        for i in range(1,limit+1):
            x+=pc(r)
            r=b-A@x
            mv+=1
            if record(i,x,r):break
        return records
    V=np.empty((M+1,len(b)))
    Z=np.empty((M,len(b)))
    i=0
    while i<limit:
        h=r/w
        beta=norm(h)
        V[0]=h/beta
        H=np.zeros((M+1,M))
        for j in range(min(M,limit-i)):
            i+=1
            v=V[:j+1]
            Z[j]=pc(V[j]*w)
            p=(A@Z[j])/w
            mv+=1+{'fg_jac2':1,'fg_jac3':2,'fg_hybrid':2}.get(mode,0)
            for _ in range(2):
                a=v@p
                H[:j+1,j]+=a
                p-=v.T@a
            hn=norm(p)
            H[j+1,j]=hn
            V[j+1]=p/max(hn,1.e-30)
            # Check every Krylov iterate and include all full residual checks in the cost.
            rhs=np.zeros(j+2);rhs[0]=beta
            y=np.linalg.lstsq(H[:j+2,:j+1],rhs,rcond=1.e-14)[0]
            candidate=x+Z[:j+1].T@y
            rc=b-A@candidate
            mv+=1
            if record(i,candidate,rc):return records
        x,r=candidate,rc
    return records

def write(p,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

def calibrate(mesh,kind,net):
    """One extra load/material, independent of all evaluation cases. No training."""
    s=System(mesh,kind,'calibration')
    b=s.rhs('calibration')
    choices=[]
    for mode in CALIBRATION:
        candidates=run(s,b,net,mode,128,TAU)
        last=candidates[-1][0]
        choices.append(dict(kind=kind,method=mode,step=last['step'],residual=last['residual'],
                            passed=last['residual']<=TAU))
    winner=min(choices,key=lambda r:(not r['passed'],r['step'],r['residual']))
    for row in choices:row['chosen']=row is winner
    return choices,winner['method']


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fine',action='store_true')
    ap.add_argument('--out',default=None)
    args=ap.parse_args()
    out=D/(args.out or ('fine' if args.fine else 'results'))
    out.mkdir(parents=True,exist_ok=True)
    net=load_network()
    grid=(16,12,12) if args.fine else GRID
    mesh=Q1(grid)
    patch=mesh.patch()
    meta=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
        pyamg=pyamg.__version__,platform=platform.platform(),device='cpu',grid_xyz=grid,
        threads=torch.get_num_threads(),blas=[(p['internal_api'],p['num_threads']) for p in threadpool_info()],
        patch=patch,nu=NU,dt=DT,T_abs=TABS,skip=float(net.jacobi_skip),disp_scale=DISP_SCALE,
        target=TAU,strict=STRICT,limit=LIMIT,restart=M,methods=METHODS,
        sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (WEIGHT,D/'equations.py',D/'transfer.py',
              ROOT/'realistic_3d/realistic_models_3d.py',ROOT/'looped_mpm/models_3d.py',ROOT/'looped_mpm/models.py')})
    (out/'environment.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('patch',patch,flush=True)
    rows,controls,systems,archive=[],[],[],{}
    rng=np.random.default_rng(20261214)
    for kind in PHYSICS:
        choices,chosen=calibrate(Q1(GRID) if args.fine else mesh,kind,net)
        print('validation',kind,chosen,flush=True)
        controls.extend(choices)
        write(out/'calibration.csv',controls)
        for mat in MATERIALS:
            t0=now()
            s=System(mesh,kind,mat)
            assembly=now()-t0
            t0=now()
            lu=splu(s.A.tocsc())
            factor=now()-t0
            for load in LOADS:
                name=kind+'_'+mat+'_'+load
                b=s.rhs(load)
                t0=now()
                ref=lu.solve(b)
                direct=now()-t0
                ref_res=residual(s,b-s.A@ref,s.scales(b))
                assert ref_res<=1e-10,(name,ref_res)
                archive[name+'__reference']=ref
                systems.append(dict(case=name,kind=kind,mat=mat,load=load,n_u=s.n_u,n_scalar=s.n_s,
                        nnz=s.A.nnz,assembly_s=assembly,direct_factor_s=factor,direct_backsolve_s=direct,
                        ref_residual=ref_res,**s.verify_coupling(b,ref)))
                methods=list(METHODS)
                if chosen not in methods:methods.append(chosen)
                print(name,end=' ',flush=True)
                for mode in rng.permutation(methods):
                    mode=str(mode)
                    series=run(s,b,net,mode,LIMIT)
                    first=next((r for r,x in series if r['residual']<=TAU),None)
                    for k,(r,x) in enumerate(series):
                        err=s.errors(x,ref)
                        key=f"{name}__{mode}__{r['step']}"
                        if k==len(series)-1 or first is r or r['step'] in (20,64):
                            archive[key]=x
                        rows.append(dict(case=name,kind=kind,mat=mat,load=load,method=mode,
                                         calibrated_choice=(chosen==mode),first_pass=first is r,
                                         final=(k==len(series)-1),saved=(key in archive),**r,**err))
                    print(mode,series[-1][0]['step'],end=' ',flush=True)
                print('',flush=True)
                write(out/'systems.csv',systems)
                write(out/'runs.csv',rows)
            np.savez_compressed(out/'fields.npz',**archive)
    print('finished',len(systems),len(rows),len(archive),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
