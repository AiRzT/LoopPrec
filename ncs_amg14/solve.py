"""Full system FGMRES(16), second GPU for the two uncompressed complex64 bases."""
from pathlib import Path
import sys, time, json, platform, resource, argparse, gc
import numpy as np
import scipy, pyamg, torch
from build import st, ROOT
from cycle import MatrixFreeAMG, compile_move

def now():
    for i in range(torch.cuda.device_count()): torch.cuda.synchronize(i)
    return time.perf_counter()

def clear():
    gc.collect()
    torch.cuda.empty_cache()
    for i in range(torch.cuda.device_count()): torch.cuda.reset_peak_memory_stats(i)

def peak():
    return dict(allocated_GiB=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())],
          reserved_GiB=[torch.cuda.max_memory_reserved(i)/2**30 for i in range(torch.cuda.device_count())],
          host_worker_peak_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)

def compare(pc):
    from compare import Schur
    g=pc.g
    ref=Schur(g)
    errors=[]
    gen=torch.Generator(device='cuda').manual_seed(913)
    for field in [0,1,2]:
        v=torch.randn(g.shape,dtype=torch.complex64,device='cuda',generator=gen)*g.mask
        if field==0:v[3]=0
        if field==1:v[:3]=0
        a,b=ref.step(v)
        x,y=pc.step(v)
        for m,n in [(x[:3],a[:3]),(x[3],a[3]),(y,b)]:
            errors.append(float((m-n).norm()/n.norm().clamp_min(1e-25)))
    print('reference relative errors',errors,flush=True)
    print('caps reference',ref.stats['levels'],flush=True)
    if not np.isfinite(errors).all() or max(errors)>0.001:
        raise ArithmeticError('fine cycle differs from explicit reference')
    return dict(errors=errors,reference=ref.stats)

def solve(pc,tol,cap,m,z_on_host=False):
    g=pc.g
    g.count=[0,0]
    pc.q.g.count=[0,0]
    work=torch.device('cuda',torch.cuda.device_count()-1)
    start=now()
    x=g.initial()
    h,res=g.residual(x)
    V=torch.empty((m+1,h.numel()),dtype=h.dtype,device=work)
    Z=torch.empty((m,h.numel()),dtype=h.dtype,device='cpu' if z_on_host else work,pin_memory=z_on_host)
    steps=0
    history=[[0,*res]]
    print('iteration start',res,flush=True)
    while steps<cap and max(res)>tol:
        n=min(m,cap-steps)
        k,H,y=st.arnoldi(h.to(work),V[:n+1],Z[:n],pc,tol)
        steps+=k
        x.add_(st.combine(Z[:k],y,h))
        del h
        h,res=g.residual(x)
        dt=now()-start
        history.append([steps,*res,dt])
        print('iteration',steps,'%.6g %.6g'%tuple(res),round(dt,3),'s',peak()['allocated_GiB'],flush=True)
    return x,dict(tol=tol,cap=cap,steps=steps,restart=m,z_host=z_on_host,history=history,
          solve_s=now()-start,passed=max(res)<=tol,u=res[0],q=res[1],
          physical_H8_calls=g.count,modified_H8_calls=pc.q.g.count,**peak())

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',type=int)
    parser.add_argument('--seed',type=int,default=-1)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--z-host',action='store_true')
    parser.add_argument('--tol',type=float,default=1e-8)
    parser.add_argument('--cap',type=int,default=6000)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    if opt.check and opt.scale>2:raise ValueError('reference matrix size')
    if opt.out.exists():raise FileExistsError(opt.out)
    opt.out.parent.mkdir(exist_ok=True,parents=True)
    d=Path('cache')/f's{opt.scale}_{opt.seed}'
    log=json.loads((d/'built.json').read_text())
    torch.set_num_threads(6 if opt.z_host else 1)
    torch.manual_seed(20261212)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    env=dict(gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
       torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),
       numpy=np.__version__,scipy=scipy.__version__,pyamg=pyamg.__version__)
    print('environment',env,flush=True)
    st.kernel()
    compile_move()
    case,name,_=st.ex.bench.sample(opt.seed)
    start=now()
    g=st.Grid(case,opt.scale,True)
    common=now()-start
    print('grid',g.stats,'mesh',common,flush=True)
    assert g.stats['dof']==log['dof']
    clear()
    start=now()
    pc=MatrixFreeAMG(g,d)
    setup=now()-start
    setup_peak=peak()
    print('GPU setup',setup,setup_peak,flush=True)
    check=compare(pc) if opt.check else None
    clear()
    start=now()
    solve(pc,opt.tol,4,4,opt.z_host)
    warm=now()-start
    clear()
    x,row=solve(pc,opt.tol,opt.cap,16,opt.z_host)
    row.update(**g.stats,problem=name,case=opt.seed,env=env,solver='Schur-SA-AMG-mf',
          gpu_setup_s=setup,gpu_setup_peak=setup_peak,gpu_grid_s=common,warmup_s=warm,
          build=log,levels=pc.stats,reference_check=check)
    row['stages_s']=log['mesh_s']+log['setup_s']+common+setup+row['solve_s']
    st.save(opt.out,row)
    field=x[:,0].cpu().numpy()
    audit=st.check(g.cfg,g.axes,g.info,field,threads=8)
    row['audit']=audit
    row['cpu_pass']=max(audit['fp64_u'],audit['fp64_q'])<=opt.tol and audit['fixed_max']==0
    st.save(opt.out,row)
    print('independent',audit,flush=True)
    if not (row['passed'] and row['cpu_pass']):raise ArithmeticError('CPU/GPU acceptance')
    if opt.scale==14:
        np.save(d/'field.npy',field)
    print('FINISHED',row['stages_s'],row['solve_s'],row['steps'],flush=True)

if __name__=='__main__':main()
