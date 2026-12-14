"""Harmonic Biot, identical matrix-free Arnoldi and per-particle acceptance tests."""
import argparse, csv, gc, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'ncs_validation'),str(ROOT/'ncs_validation/accelerator'),str(ROOT)]
import scale as sc
from compact import grouped
from realistic_3d.realistic_mpm_3d import generate_realistic_trench_case_3d
from assembly import assemble
import mg

ORDERS = list(itertools.permutations(('cnn','amg','gmg')))
TRIALS = [(1,.35,.55),(2,.35,.55),(2,.23,.16),(3,.4,.6),(4,.4,.6),(5,.4,.6)]
now = sc.now
TAU = sc.TAU

def append(path,row):
    with path.open('a',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(row))
        if f.tell()==0:
            writer.writeheader()
        writer.writerow(row)

def sample(i):
    if i < 0:
        name = ['Trench3D_ID_Oblique','Trench3D_HardOOD_Oblique'][-i-1]
        meta = next(c for c in json.loads((sc.COMSOL_DIR/'cases_manifest.json').read_text())['cases']
                    if c['case_id']==name)
        return sc.load_comsol_benchmark_case(meta), name, str(meta['k_contrast'])
    geom = sc.StretchedMPMGeometry3D(sc.RealisticFlume3DConfig())
    axes = (geom.x_cells_1d,geom.y_cells_1d,geom.z_cells_1d)
    seed = 2026121200+i
    case = generate_realistic_trench_case_3d(np.random.default_rng(seed),geom.cfg,*axes,
                                            hard_ood=i>=12,allow_uniform=False)
    field = case['log10k']
    case['log10k_grid'] = (*axes,field)
    return case,str(seed),hashlib.sha256(field.tobytes()).hexdigest()

def verify(sysdata,fast,blocks,ix):
    m,b,x0,_,_,apply = sysdata
    x = torch.randn_like(x0)*torch.stack([b[k] for k in sc.FREE])
    ref = apply(x)
    K,D,S,B,F = blocks
    n = K.shape[0]
    u = x.flatten()[ix].cpu().numpy()
    y = np.r_[K@u[:n]+F@u[n:],D@u[:n]+B@u[n:]]
    g = ref.flatten()[ix].cpu().numpy()
    rel = lambda p,q: float(np.linalg.norm(p-q)/np.linalg.norm(q))
    errors = [rel(y[:n],g[:n]),rel(y[n:],g[n:])]
    errors += [float((a-z).norm()/z.norm()) for a,z in zip(fast(x),ref)]
    # Isolate cross-block errors which can be masked in mixed inputs.
    for block in (0,1):
        v = x.clone()
        if block:
            v[:3] = 0
            y = np.r_[F@u[n:],B@u[n:]]
        else:
            v[3] = 0
            y = np.r_[K@u[:n],D@u[:n]]
        target = apply(v).flatten()[ix].cpu().numpy()
        errors += [rel(y[:n],target[:n]),rel(y[n:],target[n:])]
    print('operator errors',errors,flush=True)
    if max(errors)>2e-5 or not np.isfinite(errors).all():
        raise ArithmeticError(errors)
    return errors

def graph(fn,x,enabled):
    if not enabled:
        return fn
    z = torch.randn_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            ref = fn(z)
    torch.cuda.current_stream().wait_stream(stream)
    G = torch.cuda.CUDAGraph()
    with torch.cuda.graph(G,stream=stream):
        out = fn(z)
    def replay(r):
        z.copy_(r)
        G.replay()
        return out
    probe = torch.randn_like(z)
    ref = fn(probe)
    rel = [float((a-b).norm()/b.norm()) for a,b in zip(replay(probe),ref)]
    if not all(e<1e-4 for e in rel):
        raise RuntimeError(('graph mismatch',rel))
    return replay

def solve(sysdata,act,limit,restart):
    m,b,x,rhs,W,apply = sysdata
    start = now()
    total = 0
    history = []
    def check(y):
        r = (rhs-apply(y))/W
        eu,ep = float(r[:3].norm()),float(r[3].norm())
        if not (np.isfinite(eu) and np.isfinite(ep)):
            raise FloatingPointError((total,eu,ep))
        history.append((total,eu,ep))
        return r,max(eu,ep)
    r,err = check(x)
    d = torch.complex128
    cap = min(limit,restart)
    V = torch.empty((cap+1,x.numel()),device='cuda',dtype=d)
    Z = torch.empty((cap,x.numel()),device='cuda',dtype=x.dtype)
    while total<limit and err>TAU and np.isfinite(err):
        beta = r.norm()
        V[0] = r.flatten()/beta
        steps = min(limit-total,cap)
        H = torch.zeros((steps+1,steps),device='cuda',dtype=d)
        for j in range(steps):
            total += 1
            dz,wd = act(V[j].view_as(x).to(x.dtype)*W)
            Z[j] = dz.flatten()
            w = wd.flatten().to(d)
            v = V[:j+1]
            for _ in range(2):
                h = (v @ w.conj()).conj()
                H[:j+1,j] += h
                w -= v.T @ h
            hn = w.norm()
            H[j+1,j] = hn
            V[j+1] = w/hn.clamp_min(1e-20)
            k = j+1
            if k%4 and k!=steps:
                continue
            h = H[:k+1,:k].cpu().numpy()
            e = np.zeros(k+1,dtype=np.complex128)
            e[0] = float(beta)
            y = np.linalg.lstsq(h,e,rcond=1e-13)[0]
            if k!=steps and np.linalg.norm(e-h@y)>1.42*TAU:
                continue
            trial = x+(Z[:k].T @ torch.as_tensor(y,device='cuda',dtype=x.dtype)).view_as(x)
            r,err = check(trial)
            if err<=TAU or k==steps:
                x = trial
                break
    dt = now()-start
    _,eu,ep = history[-1]
    return dict(steps=total,eps_u=eu,eps_q=ep,passed=int(max(eu,ep)<=TAU),solve_s=dt,
                peak_bytes=torch.cuda.max_memory_allocated(),history=json.dumps(history))

def measure(sysdata,fast,model,case,method,configs,stats,args,output):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m,b,x,rhs,W,apply = sysdata
    start = now()
    assembly = 0.
    check = 0.
    errors = []
    if method=='cnn':
        pre = m.precompute_batch(b)
        diag = torch.stack([pre[k] for k in ('du','dv','dw','dp')])
        del pre
        cnn = sc.coarse_map(m,b,model,case,True)
        def pc(r):
            return r/diag + cnn(r)
    else:
        ix = torch.nonzero(torch.stack([b[k] for k in sc.FREE]).flatten()).ravel()
        blocks = assemble(m,b)
        t = now()
        assembly = t-start
        errors = verify(sysdata,fast,blocks,ix)
        check = now()-t
        np.random.seed(3407)
        solver = mg.build(m,b,blocks,method)
        print(method,solver.levels,flush=True)
        del blocks
        def pc(r):
            val = solver(r.flatten()[ix],nu,wu,wq)
            return torch.zeros_like(r).view(-1).index_copy_(0,ix,val).view_as(r)
    ready = now()-start-check
    def step(r):
        z = pc(r)
        return z,fast(z)/W
    for nu,wu,wq in configs:
        t = now()
        act = graph(step,x,args.graph)
        prep = now()-t
        solve(sysdata,act,4,args.restart)
        warm = now()-t-prep
        for rep in range(1,args.repeats+1):
            row = solve(sysdata,act,args.max_it,args.restart)
            end = ready+prep+row['solve_s']
            record = dict(**stats,method=method,nu=nu,wu=wu,wq=wq,rep=rep,
                          assembly_s=assembly,setup_other_s=ready-assembly,graph_s=prep,
                          warmup_s=warm,setup_s=ready+prep,method_s=end,
                          full_s=stats['common_s']+end,verify_s=check,operator_errors=json.dumps(errors),**row)
            append(output,record)
            print(stats['case'],method,nu,wu,wq,rep,row['steps'],row['passed'],
                  'solve',round(row['solve_s'],4),'first',round(end,4),flush=True)
        del act

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase',choices=['pilot','test','scale'],default='pilot')
    p.add_argument('--scales',type=int,nargs='+',default=[2])
    p.add_argument('--indices',type=int,nargs='+')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--restart',type=int,default=160)
    p.add_argument('--max-it',type=int,default=800)
    p.add_argument('--graph',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--out',type=Path,default=HERE)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True)
    path = out/(args.phase+'.csv')
    torch.manual_seed(20261212)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pilot = args.phase=='pilot'
    model = None
    if pilot:
        selected = {'amg':TRIALS,'gmg':TRIALS}
    else:
        data = list(csv.DictReader((out/'pilot.csv').open()))
        selected = {'cnn':[(0,0,0)]}
        for method in ('amg','gmg'):
            scores = []
            for c in TRIALS:
                group = [r for r in data if r['method']==method and
                         (int(r['nu']),float(r['wu']),float(r['wq']))==c]
                assert sorted(int(r['rep']) for r in group)==[1,2,3]
                if all(int(r['passed']) for r in group):
                    scores.append((np.median([float(r['solve_s']) for r in group]),c))
            selected[method] = [min(scores)[1]]
        model = sc.RealisticLoopedMPM3D(base=16)
        model.load_state_dict(torch.load(sc.OUT_DIR/'realistic_3d_checkpoints.pt',
                              map_location='cpu',weights_only=True)['looped_f'])
        model.cuda().eval().requires_grad_(False)
    print(torch.cuda.get_device_name(),torch.__version__,args,selected,flush=True)
    for s in args.scales:
        for i in args.indices or ([-1] if pilot else (range(24) if args.phase=='test' else [-1,-2])):
            case,key,sig = sample(i)
            gc.collect()
            torch.cuda.empty_cache()
            t = now()
            stats,sysdata = sc.build(s,case)
            fast = grouped(*sysdata[:2])
            common = now()-t
            order = ('amg','gmg') if pilot else ORDERS[i%6]
            print('grid',s,key,stats,flush=True)
            for slot,method in enumerate(order):
                info = dict(case=key,input_id=sig,grid=s,group='pilot' if pilot else
                            ('ID' if (0<=i<12 or i==-1) else 'OOD'),order=slot,free=stats['dof_free'],
                            common_s=common,graph=args.graph,restart=args.restart,cap=args.max_it,tol=TAU)
                measure(sysdata,fast,model,case,method,selected[method],info,args,path)
            del sysdata,fast
if __name__=='__main__':
    main()
