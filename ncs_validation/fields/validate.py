"""Integrate the compact H8 product into the frozen coarse correction.

Real residual checks always call the original particle operator. Compare fields
at two tolerances on the same discrete system. No reference labels are loaded.
"""
from pathlib import Path
import argparse, os, inspect, json, sys, hashlib, gc, time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent), str(HERE.parent/'accelerator')]
import scale as sc
from compact import grouped

# Preserve the frozen scaling driver and the original stopping test.
def adapted():
    source=inspect.getsource(sc.solve)
    key='w = (apply(dz) / weights)'
    assert source.count(key)==1
    source=source.replace(key,'w = (multiply(dz) / weights)')+'\n    return x\n'
    ns=dict(vars(sc))
    exec(compile(source,'compact_solve','exec'),ns)
    return ns

def delta(x,y):
    return float((x-y).norm()/y.norm())

@torch.inference_mode()
def run(case_idx,s,methods,tolerances):
    sc.torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    tag=['sun','id','ood'][case_idx]
    sub=HERE/f'{tag}_x{s}'
    sub.mkdir(exist_ok=True)
    meta=json.loads((sc.COMSOL_DIR/'cases_manifest.json').read_text())['cases'][case_idx]
    case=sc.load_comsol_benchmark_case(meta)
    model=sc.RealisticLoopedMPM3D(base=16)
    model.load_state_dict(torch.load(sc.OUT_DIR/'realistic_3d_checkpoints.pt',map_location='cpu',weights_only=True)['looped_f'])
    model.cuda().eval().requires_grad_(False)
    stats,sysdata=sc.build(s,case)
    m,b,x0,rhs,weights,orig=sysdata
    ns=adapted()
    ns['multiply']=grouped(m,b)
    args=argparse.Namespace(restart=40 if s>=5 else 160, max_it=1600, coarse_weight=1.,basis='complex128')
    out={}
    results={}
    for method,tol in [(method,tolerances[0]) for method in methods]+[('coarse_learned',t) for t in tolerances[1:]]:
        key=f'{method}_{tol:g}'
        ns['TAU']=tol
        fn=sub/(key+'.json')
        row=dict(stats,scale=s,method=method,tau=tol,case=meta['case_id'],gpu=torch.cuda.get_device_name(),
                 torch=torch.__version__,restart=args.restart,max_it=args.max_it,status='running')
        x=ns['solve'](sysdata,model,method,args,row,fn,case)
        r=(rhs-orig(x))/weights
        row['recheck']=[float(r[:3].norm()),float(r[3].norm())]
        results[key]=row
        sc.save(fn,row)
        if row['converged'] and max(row['recheck'])<=tol:
            out[key]=x.clone()
        print(tag,s,key,row['status'],row['recheck'],flush=True)
    arrays={k:v.squeeze(1).cpu().numpy() for k,v in out.items()}
    arrays.update(zip(('x','y','z'),sc.build_stretched_nodes_1d(m.cfg)))
    arrays['mask']=torch.stack([b[k] for k in sc.FREE]).squeeze(1).cpu().numpy()
    np.savez_compressed(sub/'fields.npz',**arrays)
    summary={'case':meta['case_id'],'scale':s,'passes':list(out),'comparisons':{}}
    ref='coarse_learned_'+format(tolerances[-1],'g')
    if len(tolerances)>1 and ref in out:
        y=out[ref]
        mask=torch.stack([b[k] for k in sc.FREE])
        for k,x in out.items():
            if k!=ref:
                summary['comparisons'][k]=dict(ref=ref,rel_displacement=delta(x[:3],y[:3]),
                                               rel_pressure_free=delta(x[3][mask[3]],y[3][mask[3]]))
    sc.save(sub/'metrics.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--scales',nargs='+',type=int,default=[3,5])
    ap.add_argument('--cases',nargs='+',type=int,default=[1,2])
    ap.add_argument('--tight',type=float,default=3e-5)
    a=ap.parse_args()
    for s in a.scales:
        for ix in a.cases:
            gc.collect()
            torch.cuda.empty_cache()
            run(ix,s,['coarse_learned','coarse_jacobi'],[.003,a.tight])
