"""Fixed-seed expansion on unseen draws of the existing trench family."""
from pathlib import Path
import sys, hashlib, json, itertools, csv, gc, argparse, os
from types import SimpleNamespace
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fields'))
from validate import sc, adapted, grouped
from realistic_3d.realistic_mpm_3d import generate_realistic_trench_case_3d

METHODS=('coarse_learned','coarse_jacobi','learned')
ORDERS=list(itertools.permutations(METHODS))
SEEDS=list(range(2026121200,2026121224))
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(20261212)
    dest=HERE/'raw'
    dest.mkdir(exist_ok=True)
    args=SimpleNamespace(restart=160, max_it=800, coarse_weight=1., basis='complex128')
    checkpoint=sc.OUT_DIR/'realistic_3d_checkpoints.pt'
    files=[Path(__file__),Path(sc.__file__),HERE.parent/'fields/validate.py',HERE.parent/'accelerator/compact.py',checkpoint]
    hashes={f.name:digest(f) for f in files}
    sc.save(HERE/'design.json',dict(seeds=SEEDS,order=ORDERS,methods=METHODS,threshold=sc.TAU,scale=2,
                split='ID for the first twelve seeds, hard OOD for the next twelve',sha256=hashes,**vars(args)))
    model=sc.RealisticLoopedMPM3D(base=16)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['looped_f'])
    model.cuda().eval().requires_grad_(False)
    geom=sc.StretchedMPMGeometry3D(sc.RealisticFlume3DConfig())
    axes=(geom.x_cells_1d, geom.y_cells_1d, geom.z_cells_1d)
    ns=adapted()
    for i,seed in enumerate(SEEDS):
        gc.collect()
        torch.cuda.empty_cache()
        hard=i>=12
        case=generate_realistic_trench_case_3d(np.random.default_rng(seed),geom.cfg,*axes,hard_ood=hard,allow_uniform=False)
        field=case['log10k']
        case['log10k_grid']=(*axes,field)
        meta={k:float(v) for k,v in case.items() if k not in ('log10k','log10k_grid')}
        np.savez_compressed(dest/f'{seed}.npz',x=axes[0],y=axes[1],z=axes[2],field=field,**meta)
        t0=sc.now()
        stats,sysdata=sc.build(2,case)
        ns['multiply']=grouped(*sysdata[:2])
        build=sc.now()-t0
        for index,method in enumerate(ORDERS[i%6]):
            row=dict(stats,seed=seed,group='ood' if hard else 'id',scale=2,order=index,method=method,
                  gpu=torch.cuda.get_device_name(),torch=torch.__version__,tau=sc.TAU,common_build_s=build,
                  contrast=float(10.**np.ptp(field.astype(float))),status='running',**vars(args))
            path=dest/f'{seed}_{method}.json'
            ns['solve'](sysdata,model,method,args,dict(row),path,case,True)
            x=ns['solve'](sysdata,model,method,args,row,path,case)
            sc.save(path,row)
            del x
        del sysdata,ns['multiply']
    print('HOLDOUT COMPLETE')

def report():
    keys=('group','seed','contrast','scale','order','method','status','iters','eps_u','eps_q','eps_blk',
          'common_build_s','setup_s','solve_s','total_s','peak_allocated_bytes')
    data={}
    with (HERE/'results.csv').open('w',encoding='utf8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=keys,extrasaction='ignore')
        w.writeheader()
        for s in SEEDS:
            data[s]={}
            for method in METHODS:
                r=json.loads((HERE/'raw'/f'{s}_{method}.json').read_text())
                assert r['status'] in ('converged','iteration_limit')
                assert r['converged']==(max(r['eps_u'],r['eps_q'])<=.003)
                w.writerow(r)
                data[s][method]=r
    out={}
    for split,seeds in [('id',SEEDS[:12]),('ood',SEEDS[12:]),('all',SEEDS)]:
        summary={}
        for method in METHODS:
            part=[data[s][method] for s in seeds]
            summary[method]=dict(n=len(part),passed=sum(r['converged'] for r in part),
                              med_iterations_all=float(np.median([r['iters'] for r in part])),
                              worst_residual=max(r['eps_blk'] for r in part))
            if method==METHODS[0]:continue
            pairs=[(data[s][method],data[s][METHODS[0]]) for s in seeds]
            ratios=np.array([a['total_s']/b['total_s'] for a,b in pairs if a['converged'] and b['converged']])
            if len(ratios):
                rng=np.random.default_rng(20261212)
                interval=np.percentile(np.median(rng.choice(ratios,(10000,len(ratios))),axis=1),[2.5,97.5])
                summary[method].update(paired=len(ratios),median_ratio=float(np.median(ratios)),
                         faster_coarse_nn=int((ratios>1).sum()),case_bootstrap95=interval.tolist())
        out[split]=summary
    sc.save(HERE/'summary.json',out)
    print(out)
if __name__=='__main__':
    if '--report-only' not in sys.argv: run()
    report()
