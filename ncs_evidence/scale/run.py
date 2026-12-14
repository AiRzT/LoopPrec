"""Preselected case indices are the first two examples from each existing split."""
from engine import *
from argparse import ArgumentParser
from recovery import project
TOLS=[.003,1.e-6,1.e-8]
METHODS=['add','loop','bottom','don','same','jac','gmg','amg']
def solve(g,op,restart,limit,tols=TOLS):
    # Common mixed-precision right FGMRES. All checked candidates use the
    # physical complex128 residual. Probe at most every four Krylov steps.
    t=now()
    x=g.initial()
    h,norms=g.residual(x)
    V=torch.empty(restart+1,h.numel(),device=h.device,dtype=h.dtype)
    Z=torch.empty_like(V[:-1])
    steps=0
    history=[[0,*norms]]
    event=0
    out=[]
    exclude=0.
    while steps<limit and event<len(tols):
        beta=h.norm()
        V[0]=h.flatten()/beta
        n=min(restart,limit-steps)
        H=torch.zeros((n+1,n),device=V.device,dtype=V.dtype)
        # A reliable update at least every restart. Rebuild if predictions
        # fall below 1e-4 of the starting norm to control residual gaps.
        for j in range(n):
            z,w=op(V[j].view_as(h))
            Z[j]=z.flatten()
            w=w.flatten()
            v=V[:j+1]
            for _ in range(2):
                a=project(v,w)
                H[:j+1,j]+=a
                w-=v.T@a
            hn=w.norm()
            H[j+1,j]=hn
            V[j+1]=w/hn.clamp_min(1e-25)
            k=j+1
            steps+=1
            if k%4 and k!=n:continue
            small=H[:k+1,:k].cpu().numpy().astype(np.complex128)
            e=np.zeros(k+1,np.complex128);e[0]=float(beta)
            y=np.linalg.lstsq(small,e,rcond=1e-12)[0]
            est=np.linalg.norm(e-small@y)
            update=k==n or est<1.e-4*e[0].real
            if not update and est>1.42*tols[event]:continue
            q=x+(Z[:k].T@torch.as_tensor(y,device=Z.device,dtype=Z.dtype)).view_as(x)
            rr,ne=g.residual(q)
            history.append([steps,*ne])
            def snapshot(target):
                nonlocal exclude
                end=now()
                info=dict(tau=target,steps=steps,gpu_u=ne[0],gpu_q=ne[1],solve_s=end-t-exclude,
                          peak_gib=torch.cuda.max_memory_allocated()/2**30,fp64_calls=len(history))
                out.append((info,q[:,0].cpu().numpy().copy()))
                exclude+=now()-end
            while event<len(tols) and max(ne)<=tols[event]:
                snapshot(tols[event])
                event+=1
            if event==len(tols):break
            if steps==limit:
                for target in tols[event:]:snapshot(target)
                break
            if update:
                x,h,norms=q,rr,ne
                break
    return out,history

def trial(g,name,net,tag,order,build,opts):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t=now()
    pc,meta=make_pc(g,tag,net)
    a=now()
    op,gerr=capture(g,pc)
    b=now()
    setup=b-t
    rows=[]
    out,hist=solve(g,op,opts.restart,opts.cap)
    saved={}
    for record,field in out:
        verify=cpu_check.check(g.cfg,g.axes,g.info,field,threads=4)
        tau=record['tau'];err=max(verify['fp64_u'],verify['fp64_q'])
        gap=np.max(np.abs(np.asarray([record['gpu_u'],record['gpu_q']])-[verify['fp64_u'],verify['fp64_q']]))
        assert gap<1e-8*max(err,.001) and verify['fixed_max']==0.,(verify,record,gap)
        row=dict(case=name,scale=g.s,group='ID' if int(name)<2026121212 else 'hard',dof=g.stats['dof'],tag=tag,
                 rep=opts.rep,order=order,cap=opts.cap,restart=opts.restart,passed=bool(err<=tau),
                 **record,cpu_u=verify['fp64_u'],cpu_q=verify['fp64_q'],bc_max=verify['fixed_max'],
                 gap=float(gap),build_s=build,preconditioner_s=a-t,capture_s=b-a,setup_s=setup,
                 method_s=setup+record['solve_s'],total_s=build+setup+record['solve_s'],
                 nn_calls=meta['network_per_it']*record['steps'],h8_fine32=meta['fine_per_it']*record['steps'])
        rows.append(row)
    return dict(rows=rows,history=hist,preconditioner=meta,graph_probe=gerr,grid=g.stats)
def output(out):
    rows=[r for path in sorted(out.glob('r*_s*_*.json')) for r in json.loads(path.read_text())['rows']]
    if rows:
        with (out/'all.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)

@torch.inference_mode()
def main():
    p=ArgumentParser()
    p.add_argument('--scales',nargs='+',type=int,default=[3,4])
    p.add_argument('--cases',nargs='+',type=int,default=[0,12,1,13])
    p.add_argument('--methods',choices=sorted(set(METHODS+list(BASE))),nargs='+',default=METHODS)
    p.add_argument('--restart',type=int,default=64)
    p.add_argument('--rep',type=int,default=1)
    p.add_argument('--cap',type=int,default=1024)
    p.add_argument('--dest',default='runs')
    opts=p.parse_args()
    out=D/opts.dest
    out.mkdir(exist_ok=True)
    nets=load_nets()
    env=dict(cuda=torch.version.cuda,torch=torch.__version__,device=torch.cuda.get_device_name(),
             python=sys.version,tols=TOLS,params=PARAM,arguments=vars(opts),
             weights={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in [
                    source.n.CHECKPOINT,R/'hints_comparison/biot_don.pt',R/'hints_comparison/matched/skipdon.pt']})
    (out/time.strftime('config_%Y%m%d_%H%M%S.json')).write_text(json.dumps(env,indent=2))
    # Warm the common CUDA kernels, graph capture, sparse operations, FGMRES
    # and CPU runtime. Method-specific capture is still included per case.
    gw=Grid(case('2026121202'),1)
    for tag in ['jac','loop','don','same','gmg','amg','add']:
        if tag not in opts.methods or tag in ('jac','loop','don','same'):continue
        pc,_=make_pc(gw,tag,nets)
        op,_=capture(gw,pc)
        solve(gw,op,4,4)
        del op,pc
    gw=Grid(case('2026121202'),2)
    for tag in ('jac','loop','don','same',*BASE):
        if tag not in opts.methods:continue
        pc,_=make_pc(gw,tag,nets)
        op,_=capture(gw,pc)
        solve(gw,op,4,4)
        del op,pc
    del gw
    print('warmup done',flush=True)
    for s in opts.scales:
        for ix in opts.cases:
            name=str(2026121200+ix)
            c=case(name)
            gc.collect();torch.cuda.empty_cache()
            t=now()
            g=Grid(c,s)
            build=now()-t
            order=np.random.default_rng(67100+ix+10*s+1000*opts.rep).permutation(opts.methods)
            print(s,name,g.stats['dof'],round(build,2),order,flush=True)
            for j,tag in enumerate(order):
                dst=out/f'r{opts.rep}_s{s}_{name}_{tag}.json'
                if dst.exists():continue
                result=trial(g,name,nets,str(tag),j,build,opts)
                tmp=dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(result,indent=1,allow_nan=False))
                tmp.replace(dst)
                output(out)
                last=result['rows'][-1]
                print(s,name,tag,[r['steps'] for r in result['rows']],round(last['setup_s'],3),round(last['solve_s'],3),round(last['peak_gib'],2),last['passed'],flush=True)
            del g
if __name__=='__main__':main()
