"""Frozen frequency network. No assembled or Galerkin coarse solve in any arm.
Run with the project's usual CUDA environment. Truth is only used inside score().
"""
from references import D,ROOT,CASES,get_case,COMSOL_DIR,np,sys,hashlib,json,time
from ncs_validation import scale as sc
from realistic_3d.realistic_models_3d import RealisticSinglePassUNet3D
from realistic_3d.train_realistic_3d import project_field_to_eval_grid
import torch,csv,math,gc
K=(0,1,2,4,8,12,16,20,28,32,48,64,96,128,160,192,224,256,320,384,448,512)
METHODS=('network','cold','no_skip','damped','skip_only','minres','jac_minres','fg_net','fg_jac','single')
TAU=.003
CHECKPOINT=sc.OUT_DIR/'realistic_3d_checkpoints.pt'
def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()
def error(x,ref):
    return float(100*np.linalg.norm(x-ref)/np.linalg.norm(ref))
def make_score(name,case,mask):
    with np.load(D/'refs'/f'{name}.npz') as f:
        ref=f['x'].astype(np.complex128)
        assert max(float(f[k]) for k in ('fp64_q','fp64_u'))<TAU/10
    free=mask[:,0].cpu().numpy()
    if name in CASES[:3]:
        geom=sc.StretchedMPMGeometry3D(sc.RealisticFlume3DConfig())
        with np.load(COMSOL_DIR/'eval_grid.npz') as f:grid=dict(f)
        with np.load(COMSOL_DIR/'comsol_results.npz') as f:com=np.stack([f[f'{name}_fine_{i}'] for i in 'uvwq'])
        z,y,x=np.meshgrid(*[grid[c+'_nodes'] for c in 'zyx'],indexing='ij')
        valid=(x-case['xc'])**2+(z-case['zc'])**2>=geom.cfg.pipe_radius**2
    def score(x):
        a=x[:,0].cpu().numpy().astype(np.complex128)
        assert np.array_equal(ref[~free],a[~free])
        q=error(a[3][free[3]],ref[3][free[3]])
        u=error(a[:3][free[:3]],ref[:3][free[:3]])
        cq=cu=''
        if name in CASES[:3]:
            b=np.stack([project_field_to_eval_grid(geom,h,grid) for h in a])
            cq=error(b[3,valid],com[3,valid])
            cu=error(b[:3,valid],com[:3,valid])
        return dict(q_pct=q,u_pct=u,comsol_q_pct=cq,comsol_u_pct=cu)
    return score
def load_models():
    cp=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    net=sc.RealisticLoopedMPM3D(base=16)
    sp=RealisticSinglePassUNet3D(base=22)
    for m,k in ((net,'looped_f'),(sp,'sp4_f')):
        m.load_state_dict(cp[k])
        m.eval().requires_grad_(False).cuda()
    return net,sp
def pack(x):
    return sc.pack_complex_4(*x)
def unpack(y,batch):
    return torch.stack(sc.unpack_complex_4_roller(y,batch))
def run(name,method,system,net,sp,score,cap,writer,store):
    mpm,batch,x0,rhs,W,apply=system
    fg=method.startswith('fg_')
    mr=method in ('minres','jac_minres')
    use_net=method not in ('skip_only','jac_minres','fg_jac','single')
    torch.cuda.reset_peak_memory_stats()
    initial_bytes=torch.cuda.memory_allocated()
    t=timestamp()
    pre=mpm.precompute_batch(batch)
    diag=torch.stack([pre[k] for k in ('du','dv','dw','dp')])
    gates=net.encode_material(pre['static_feats']) if use_net else None
    def direction(r):
        a=r/diag
        if not use_net:return a
        r8=pack(a)
        rms=r8.square().mean().sqrt()
        scaled=r8/rms.clamp_min(1e-20)
        out=net.apply_vcycle(scaled,gates)
        if method=='no_skip':out=out-net.jacobi_skip*scaled
        return unpack(rms*out,batch)
    setup=timestamp()-t
    t=timestamp()
    x=x0.clone()
    if method=='cold':
        x[3].masked_fill_(batch['flu_free'],0.)
    if method=='single':
        x=torch.stack(sp(mpm,batch,pre)[-1])
    r=rhs-apply(x)
    start=1 if method=='single' else 0
    mv=1+start
    skipped=0.
    passed=False
    def record(k,y,rr):
        nonlocal skipped,passed
        rel=rr/W
        ru=float(rel[:3].double().norm()) if not rel.is_complex() else float(rel[:3].to(torch.complex128).norm())
        rq=float(rel[3].to(torch.complex128).norm())
        peak=torch.cuda.max_memory_allocated()
        end=timestamp()
        bad=not math.isfinite(max(ru,rq)) or not math.isfinite(rq)
        if writer:
            info=score(y) if not bad else dict(q_pct=float('inf'),u_pct=float('inf'),comsol_q_pct='',comsol_u_pct='')
            status='nonfinite' if bad else 'diverged' if max(ru,rq)>1e6 else 'pass' if max(ru,rq)<=TAU else 'above'
            writer.writerow(dict(case=name,method=method,steps=k,matvecs=mv,net_calls=k if use_net or method=='single' else 0,
                ru=ru,rq=rq,status=status,setup_s=setup,solve_s=end-t-skipped,total_s=setup+end-t-skipped,
                peak_mib=peak/2**20,work_mib=(peak-initial_bytes)/2**20,**info))
            if (k==20 and name in CASES[:3]) or (not passed and status=='pass') or k==1 and method=='single':
                store[f'{method}_{k}']=y[:,0].cpu().numpy().copy()
            if status=='pass':passed=True
        skipped+=timestamp()-end
        return bad or max(ru,rq)>1e6 or (k>=64 and passed)
    if record(start,x,r) or method=='single':return
    if not fg:
        for i in range(1,cap+1):
            z=direction(r)
            if method=='skip_only':z=z*net.jacobi_skip
            if method=='damped':z=z*.25
            if mr:
                # Same one-direction complex minimizer in the diagonally scaled
                # and packed residual metric as RealisticLoopedMPM3D.forward.
                ar=pack(apply(z)/diag)
                rr=pack(r/diag)
                mv+=1
                ar=torch.complex(ar[:,0::2],ar[:,1::2])
                rr=torch.complex(rr[:,0::2],rr[:,1::2])
                alpha=(ar.conj()*rr).sum()/(ar.conj()*ar).real.sum().clamp_min(1e-24)
                z=z*alpha
            x=x+z
            r=rhs-apply(x)
            mv+=1
            if i in K and record(i,x,r):break
        return
    m=min(160,cap)
    V=torch.empty((m+1,x.numel()),device=x.device,dtype=torch.complex128)
    Z=torch.empty((m,x.numel()),device=x.device,dtype=x.dtype)
    done=0
    while done<cap:
        n=min(cap-done,m)
        beta=(r/W).norm()
        V[0]=(r/W).flatten()/beta
        H=torch.zeros((n+1,n),dtype=V.dtype,device=V.device)
        for j in range(n):
            z=direction(V[j].view_as(x).to(x.dtype)*W)
            Z[j]=z.flatten()
            w=(apply(z)/W).flatten().to(V.dtype); mv+=1
            v=V[:j+1]
            for _ in range(2):
                h=(v@w.conj()).conj()
                H[:j+1,j]+=h
                w-=v.T@h
            hn=w.norm()
            H[j+1,j]=hn
            V[j+1]=w/hn.clamp_min(1e-20)
            k=j+1
            if (done+k) not in K and k!=n:continue
            Hs=H[:k+1,:k].cpu().numpy()
            e=np.zeros(k+1,np.complex128);e[0]=float(beta)
            y=np.linalg.lstsq(Hs,e,rcond=1.e-13)[0]
            new=x+(Z[:k].T@torch.as_tensor(y,device=V.device,dtype=x.dtype)).view_as(x)
            rr=rhs-apply(new);mv+=1
            if done+k in K and record(done+k,new,rr):return
            if k==n:x,r=new,rr
        done+=n
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(912)
    net,sp=load_models()
    out=D/'runs'
    out.mkdir(exist_ok=True)
    env=dict(torch=torch.__version__,python=sys.version,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
             checkpoint=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),skip=float(net.jacobi_skip),checkpoints=K,
             tau=TAU,methods=METHODS,case_order=CASES,restart=160)
    (out/'env.json').write_text(json.dumps(env,indent=2))
    warm=False
    for idx,name in enumerate(CASES):
        if (out/f'{name}.csv').exists():continue
        case=get_case(name)
        tic=timestamp()
        stats,system=sc.build(1,case)
        build=timestamp()-tic
        mask=torch.stack([system[1][f] for f in sc.FREE])
        score=make_score(name,case,mask)
        if not warm:
            for method in METHODS:run(name,method,system,net,sp,score,4,None,{})
            warm=True
        store={}
        order=np.random.default_rng(20261213+idx).permutation(METHODS)
        tmp=out/f'{name}.part'
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames='case method steps matvecs net_calls ru rq status setup_s solve_s total_s peak_mib work_mib q_pct u_pct comsol_q_pct comsol_u_pct'.split())
            w.writeheader()
            for method in order:
                run(name,method,system,net,sp,score,512,w,store)
                f.flush()
        np.savez_compressed(out/f'{name}.npz',**store)
        (out/f'{name}.json').write_text(json.dumps(dict(build_s=build,**stats),indent=2))
        tmp.replace(out/f'{name}.csv')
        print(name,len(store),round(timestamp()-tic,2),flush=True)
        del store,system,score
        gc.collect()
if __name__=='__main__':main()
