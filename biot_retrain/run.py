"""Matched GPU Biot trials using only validation-selected checkpoints."""
from models import *
import hashlib,json,time,csv,gc,argparse
D=HERE
now=en.now
TOLS=[.003,1e-6,1e-8]
METHODS=['slow','schur','contract','fixed_schur','bottom','bottom_j12','bottom_j30','bottom_j36','bottom_don','gmg','amg']
for n in (18,24,30,42,48,54,60):en.BASE['bottom_j'+str(n)]=n
def shortname(s,i,mode):
    return f's{s}_{i:02d}_{mode}'

def trial(grid,method,nets,cap,restart,build,order):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t=now()
    pc,meta=make_pc(grid,method,nets)
    a=now()
    op,gap=en.capture(grid,pc)
    setup=now()-t
    steps,hist=fg.solve(grid,op,restart,cap,tols=TOLS)
    assert len(steps)==3
    rows=[]
    for hit,x in steps:
        chk=verify(grid,x)
        u,q=chk['fp64_u'],chk['fp64_q']
        diff=max(abs(u-hit['gpu_u']),abs(q-hit['gpu_q']))
        passed=max(u,q)<=hit['tau']
        assert diff<max(.001,u,q)*1e-8 and chk['fixed_max']==0.,(diff,chk,hit)
        assert passed or hit['steps']==cap,(chk,hit)
        rows.append(dict(method=method,order=order,**hit,cap=cap,passed=passed,
                         reason='converged' if passed else 'step_limit',cpu_u=u,cpu_q=q,gap=diff,
                         bc=chk['fixed_max'],build_s=build,setup_s=setup,pc_s=a-t,graph_s=setup-(a-t),
                         method_s=setup+hit['solve_s'],total_s=build+setup+hit['solve_s'],
                         nn_calls=meta['network_per_it']*hit['steps'],controller_at_setup=meta.get('network_at_setup',0)))
    return dict(rows=rows,history=hist,levels=meta['levels'],capture_max=max(gap)),x

def table(path):
    rows=[]
    for f in sorted(path.glob('s*.json')):
        d=json.loads(f.read_text())
        for r in d['rows']:rows.append({**d['key'],**r})
    with (path/'all.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('plan',choices=['small','main','repeat','fine','extra','feedback'])
    p.add_argument('--cap',type=int,default=1024)
    p.add_argument('--restart',type=int,default=64)
    p.add_argument('--rep',type=int,default=1)
    p.add_argument('--methods',nargs='+')
    p.add_argument('--cases',nargs='+',type=int)
    p.add_argument('--modes',nargs='+')
    p.add_argument('--scale',type=int)
    p.add_argument('--dest')
    opt=p.parse_args()
    nets=load()
    plan=opt.plan
    s=opt.scale or dict(small=1,fine=4).get(plan,2)
    ix=opt.cases or ([8,20] if s!=2 else [8,20,9,21])
    profiles=opt.modes or (list(pr.PROFILES) if s==2 else ['base',*pr.EXTREME])
    methods=opt.methods or METHODS.copy()
    dest=D/'data'/(opt.dest or plan)
    dest.mkdir(exist_ok=True,parents=True)
    env=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             python=sys.version,grid=s,profiles=profiles,indices=ix,methods=methods,arguments=vars(opt),
             tols=TOLS,weights={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [
                 en.source.n.CHECKPOINT,pr.ROOT/'hints_comparison/biot_don.pt',*sorted((D/'weights').glob('*.pt'))]})
    if 'don_tuned' in methods or 'constant' in methods:
        for f in [D/'don_weights/don_tuned.pt',D/'constant_weights/global.npz']:
            env['weights'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    config=dest/'config.json'
    if config.exists():assert json.loads(config.read_text())==env,'different command in existing folder'
    else:config.write_text(json.dumps(env,indent=2))
    rng=np.random.default_rng(120045+opt.rep)
    torch.manual_seed(134)
    warm=Grid(pr.case(7,'base'),min(2,s))
    for meth in methods:
        pc,_=make_pc(warm,meth,nets)
        op,_=en.capture(warm,pc)
        fg.solve(warm,op,4,4)
        del pc,op
    del warm
    for mode in profiles:
        for i in ix:
            name=shortname(s,i,mode)
            sequence=list(rng.permutation(methods))
            paths=[dest/f'{name}_{m}.json' for m in sequence]
            sol=D/'solutions'/(name+'.npz')
            if all(f.exists() for f in paths) and (s!=1 or sol.exists()):continue
            c=pr.case(i,mode)
            c['lift']=False
            gc.collect()
            torch.cuda.empty_cache()
            t=now()
            g=Grid(c,s)
            build=now()-t
            key=dict(plan=plan,scale=s,ix=i,split='ID' if i<12 else 'hard',mode=mode,
                     rep=opt.rep,dof=g.stats['dof'],**pr.meta(g.cfg,g.info))
            fields={}
            for k,(meth,f) in enumerate(zip(sequence,paths)):
                if f.exists() and s!=1:continue
                record,x=trial(g,str(meth),nets,opt.cap,opt.restart,build,k)
                if s==1:fields[str(meth)]=x.reshape(4,-1)
                record.update(key=key)
                tmp=f.with_suffix('.tmp')
                tmp.write_text(json.dumps(record,allow_nan=False,indent=1))
                tmp.replace(f)
                last=record['rows'][-1]
                print(name,meth,[r['steps'] for r in record['rows']],round(last['solve_s'],3),
                      last['passed'],format(max(last['cpu_u'],last['cpu_q']),'.2e'),flush=True)
                del x
            if fields:
                sol.parent.mkdir(exist_ok=True)
                np.savez_compressed(sol,**fields)
            table(dest)
            del g
if __name__=='__main__':main()
