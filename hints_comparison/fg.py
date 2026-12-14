"""Biot FGMRES. Controls isolate the network, correction schedule and hierarchy.
All V cycles use geometric transfer and a rediscretized training-grid operator.
"""
from periodic import *
sys.path.insert(0,str(ROOT/'ncs_validation/accelerator'))
from compact import grouped
from realistic_3d.realistic_mpm_3d import generate_realistic_trench_case_3d
from pathlib import Path
import time, gc, argparse
TAU=.003
CAL=['val1','val2','hard0','hard1']
DEST=HERE/'fg'
def problem(s):
    if not s.startswith('hard'):return case(s)
    g=sc.StretchedMPMGeometry3D(sc.RealisticFlume3DConfig())
    axes=g.x_cells_1d,g.y_cells_1d,g.z_cells_1d
    d=generate_realistic_trench_case_3d(np.random.default_rng(106930+int(s[4:])),g.cfg,*axes,hard_ood=True,allow_uniform=False)
    d['log10k_grid']=(*axes,d['log10k'])
    return d

def transfer(m,cm,b,cb):
    pp=[]
    for f,c in zip(sc.build_stretched_nodes_1d(m.cfg),sc.build_stretched_nodes_1d(cm.cfg)):
        mat=np.stack([np.interp(f,c,h) for h in np.eye(len(c))],1)
        pp.append(torch.as_tensor(mat,device='cuda',dtype=torch.complex64))
    masks=[torch.stack([batch[k] for k in sc.FREE]) for batch in (b,cb)]
    def op(x,down):
        for i in range(3):
            a=-1-i if down else i-3
            P=pp[-a-1]
            x=(x.transpose(a,-1)@(P if down else P.T)).transpose(a,-1)
        return x*masks[int(down)]
    return op

def make_pre(data,mode,kind,omega,alpha,overwrite):
    m,b,x0,rhs,W,A=data['sys']
    op=data['op']
    pre=m.precompute_batch(b)
    mag,dc=diagonals(m,b,pre)
    nets=data['nets']
    count=dict(fine=0,coarse=0,network=0)
    def F(r):
        count['fine']+=1
        return op(r)
    if mode in ('add','mg'):
        cm,cb,*_=sc.build(1,data['case'])[1]
        cp=cm.precompute_batch(cb)
        cmag,cc=diagonals(cm,cb,cp)
        tr=transfer(m,cm,b,cb)
        if kind!='jac':coarse_net=correction(kind,nets[kind],cm,cb,cp,cmag)
        if mode=='add':
            # The existing scale.py formula: magnitude diagonal + P N_c(P^T r).
            def add(r):
                t=tr(r,True)
                if kind=='jac':delta=t/cmag
                else:
                    count['network']+=1
                    delta=coarse_net(t)
                    if alpha!=1.:delta=alpha*delta
                return r/mag+tr(delta,False)
            return add,count
        cop=grouped(cm,cb)
        def C(r):
            count['coarse']+=1
            return cop(r.contiguous())
    if kind!='jac':
        if mode=='mg' and kind in ('don','same'):
            # Evaluate the coordinate trunk on the actual fine nodes. Restrict
            # scaled pointwise data to the 40x12x20 sensors via mass lumping.
            net=nets[kind] if kind=='don' else nets[kind].core
            T=net.basis(coords(m.cfg))
            gate=net.material(cp['static_feats'])
            mass=tr(torch.stack([b[k] for k in sc.FREE]).to(x0.dtype),True).real.clamp_min(1e-10)
            def fine_net(r):
                a=pack(tr(r/mag,True)/mass)
                z=net.project(net.rhs(a)*(1+gate))
                out=(z.view(-1,64)@T.T).reshape(1,8,*r.shape[-3:])
                if kind=='same':
                    out=out+nets[kind].jacobi_skip*pack(r/mag)
                return unpack(out,b)
        else:fine_net=correction(kind,nets[kind],m,b,pre,mag)
    if mode=='plain':
        def raw(r):
            if kind=='jac':return r/dc
            count['network']+=1
            return fine_net(r)
        return raw,count

    # One symmetric smoothing pass J-N-J. A literal PETSc-like overwrite and
    # the cumulative residual correction formulation are both evaluated.
    def smooth(r,apply,diag,net):
        y=omega*(r/diag)
        still=r-apply(y)
        if net is None and alpha<0:
            return y+omega*(still/diag)
        if net is None:
            y=y+omega*(still/diag)
        else:
            count['network']+=1
            upd=alpha*net(still)
            y=upd if overwrite else y+upd
        return y+omega*((r-apply(y))/diag)
    def single(r):
        return smooth(r,F,dc,None if kind=='jac' else fine_net)
    if mode=='hybrid':return single,count
    assert mode=='mg'
    def vcycle(r):
        z=single(r)
        rc=tr(r-F(z),True)
        ec=smooth(rc,C,cc,None if kind=='jac' else coarse_net)
        z=z+tr(ec,False)
        return z+single(r-F(z))
    return vcycle,count

def solve(data,config,cap=480,warm=False):
    tag,mode,kind,w,a,ow=config
    m,b,x0,rhs,W,A=data['sys']
    ts=n.timestamp
    torch.cuda.reset_peak_memory_stats()
    mem0=torch.cuda.memory_allocated()
    t=ts()
    prec,count=make_pre(data,mode,kind,w,a,ow)
    t0=ts()
    x=x0.clone()
    r=(rhs-A(x))/W
    true_mv=1
    restart=min(160,cap)
    V=torch.empty((restart+1,x.numel()),device='cuda',dtype=torch.complex128)
    Z=torch.empty((restart,x.numel()),device='cuda',dtype=x.dtype)
    k=0
    hist=[]
    hit=False
    while k<cap and not hit:
        nr=min(restart,cap-k)
        beta=r.norm()
        V[0]=r.flatten()/beta
        H=torch.zeros((nr+1,nr),device='cuda',dtype=V.dtype)
        for j in range(nr):
            k+=1
            z=prec(V[j].view_as(x).to(x.dtype)*W)
            Z[j]=z.flatten()
            q=(data['op'](z)/W).flatten().to(V.dtype)
            v=V[:j+1]
            for _ in range(2):
                h=(v@q.conj()).conj()
                H[:j+1,j]+=h
                q-=v.T@h
            H[j+1,j]=q.norm()
            V[j+1]=q/H[j+1,j].real.clamp_min(1.e-20)
            l=j+1
            if l%4 and l!=nr:continue
            hs=H[:l+1,:l].cpu().numpy()
            e=np.zeros(l+1,np.complex128);e[0]=float(beta)
            y=np.linalg.lstsq(hs,e,rcond=1e-13)[0]
            est=float(np.linalg.norm(e-hs@y))
            if l!=nr and est>1.42*TAU:continue
            cand=x+(Z[:l].T@torch.as_tensor(y,device='cuda',dtype=x.dtype)).view_as(x)
            rr=(rhs-A(cand))/W
            true_mv+=1
            ru,rq=[float(v.to(V.dtype).norm()) for v in (rr[:3],rr[3:])]
            hit=max(ru,rq)<=TAU
            hist.append((k,ru,rq))
            if hit or l==nr:
                x,r=cand,rr
                break
    t1=ts()
    peak=torch.cuda.max_memory_allocated()
    info=dict(case=data['name'],scale=data['scale'],dof=data['dof'],tag=tag,mode=mode,kind=kind,w=w,a=a,overwrite=ow,
              k=k,ru=ru,rq=rq,passed=hit,fine_mv=k+count['fine']+true_mv,coarse_mv=count['coarse'],network=count['network'],
              build_s=data['build'],setup_s=t0-t,solve_s=t1-t0,total_s=t1-t,incl_build_s=t1-t+data['build'],
              peak_MiB=peak/2**20,work_MiB=(peak-mem0)/2**20)
    return info,x[:,0].cpu().numpy(),hist

def make_data(name,scale,nets):
    c=problem(name)
    t=n.timestamp()
    stats,sys=sc.build(scale,c)
    op=grouped(*sys[:2])
    return dict(name=name,sys=sys,op=op,nets=nets,case=c,scale=scale,dof=stats['dof_free'],build=n.timestamp()-t)

def options(scale):
    mode='hybrid' if scale==1 else 'mg'
    configs=[]
    for kind in ('don','loop','jac'):
        if kind=='jac' and scale==1:continue
        grid=[(.6,1.,True),(.3,1.,True),(.3,1.,False),(.4,1.,False),(.3,.25,False),(.3,.0625,False)]
        if scale==2 and kind=='don':grid.extend([(.3,.015625,False),(.4,.015625,False)])
        for w,a,ow in ([(w,0.,False) for w in (.2,.3,.4,.6)] if kind=='jac' else grid):
            configs.append((mode+'_'+kind,mode,kind,w,a,ow))
    return configs

def pick(rows,scale):
    out=[]
    for config in options(scale):
        tag,mode,kind,w,a,ow=config
        sub=[r for r in rows if r['tag']==tag and (r['w'],r['a'],r['overwrite'])==(w,a,ow)]
        assert len(sub)==len(CAL)
        loss=(sum(not r['passed'] for r in sub),sum(r['k'] for r in sub),np.mean([np.log(max(r['ru'],r['rq'])) for r in sub]))
        out.append((loss,config))
    return [min(p for p in out if p[1][0]==tag)[1] for tag in sorted({c[1][0] for c in out})]

@torch.inference_mode()
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('scale',type=int,choices=[1,2])
    arg.add_argument('--stage',choices=['all','test','tune'],default='all')
    arg.add_argument('--reps',type=int,default=1)
    arg.add_argument('--count',type=int,default=24)
    args=arg.parse_args()
    s=args.scale
    nets=models()
    DEST.mkdir(exist_ok=True)
    p=DEST/f'configs{s}.json'
    if args.stage!='test':
        rows=[]
        for name in CAL:
            data=make_data(name,s,nets)
            for opt in options(s):
                info,_,hist=solve(data,opt,cap=160 if s==1 else 112)
                rows.append(info)
            del data
            save(rows,f'fg/tune{s}.csv')
            print('cal',name,[r['k'] for r in rows if r['case']==name],flush=True)
        opts=pick(rows,s)
        if s==1:
            opts+=[('plain_loop','plain','loop',0.,1.,False),('plain_jac','plain','jac',0.,0.,False)]
        else:
            opts+=[('add_'+kind,'add',kind,0.,1.,False) for kind in ('jac','loop','don')]
        p.write_text(json.dumps(opts,indent=2))
        print(opts,flush=True)
    if args.stage=='tune':return
    opts=json.loads(p.read_text())
    env=dict(device=torch.cuda.get_device_name(),python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
        Looped=hashlib.sha256(n.CHECKPOINT.read_bytes()).hexdigest(),DON=hashlib.sha256((HERE/'biot_don.pt').read_bytes()).hexdigest(),
        TAU=TAU,restart=160,cap=480,cal=CAL,cases=NAMES,options=opts)
    (DEST/f'env{s}.json').write_text(json.dumps(env,indent=2))
    warmed=False
    for i,name in enumerate(NAMES[:args.count]):
        file=DEST/f's{s}_{name}'
        if file.with_suffix('.json').exists() and file.with_suffix('.npz').exists():continue
        data=make_data(name,s,nets)
        if not warmed:
            for opt in opts:solve(data,opt,cap=4,warm=True)
            warmed=True
        rng=np.random.default_rng(20261213+i)
        rows=[];fields={};history={}
        for rep in range(args.reps):
            for j in rng.permutation(len(opts)):
                info,arr,hist=solve(data,opts[j])
                key=info['tag']+'_'+str(rep)
                fields[key]=arr
                history[key]=hist
                rows.append(dict(info,rep=rep,key=key))
        print(s,name,' '.join(f"{r['tag']} {r['k']}/{r['total_s']:.3f}" for r in rows[:len(opts)]),flush=True)
        np.savez(file.with_suffix('.npz'),**fields)
        file.with_suffix('.json').write_text(json.dumps(dict(rows=rows,history=history)))
        del data,fields
        gc.collect()
if __name__=='__main__':main()
