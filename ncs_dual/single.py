"""Single-GPU control with the same input, setup, clock boundaries and audit as run.py."""
import argparse, gc, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import torch
from parallel import st
from precision import relative_vol

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('dir',type=Path)
    p.add_argument('dual_field',type=Path)
    opt=p.parse_args()
    out=opt.dir/'single14.json'
    if out.exists():raise FileExistsError(out)
    r=json.loads((opt.dir/'lbr14.json').read_text())
    assert r['cpu_pass'] and r['passed'] and r['seed']==-1 and r['scale']==14
    assert r['tol']==1.e-8 and r['restart']==16 and r['cap']==12000
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.manual_seed(20261212)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    st.kernel()
    env=dict(gpus=[torch.cuda.get_device_name()],torch=torch.__version__,cuda=torch.version.cuda,
        python=platform.python_version(),numpy=np.__version__,
        weights_sha256=hashlib.sha256(st.ex.CP.read_bytes()).hexdigest())
    assert all(v==r['env'][k] for k,v in env.items() if k!='gpus')
    assert env['gpus']*2==r['env']['gpus']
    print('environment',env,flush=True)
    case=st.ex.bench.sample(-1)[0]
    now=st.ex.now
    gc.collect()
    torch.cuda.empty_cache()
    t=now()
    g=st.Grid(case,14,True)
    mesh=now()-t
    for k in ['dof','particles','penalty','scale']:
        assert r[k]==g.stats[k]
    assert list(g.xyz)==r['shape']
    print('grid',g.stats,mesh,flush=True)
    t=now()
    net=st.ex.configure()
    pc=st.Hierarchy(net,case,g,True,'packed')
    setup=now()-t
    gc.collect()
    torch.cuda.empty_cache()
    t=now()
    st.run(pc,'lbr',4,4,1.e-8,False)
    warm=now()-t
    gc.collect()
    torch.cuda.empty_cache()
    print('starting main solve',flush=True)
    start=time.time()
    x,b=st.run(pc,'lbr',16,12000,1.e-8,False,True)
    end=time.time()
    b.update(**g.stats,env=env,seed=-1,common_s=mesh,setup_s=setup,warmup_s=warm,
             stages_s=mesh+setup+b['solve_s'],start_epoch=start,end_epoch=end)
    np.testing.assert_allclose([r['bu'],r['bq'],*r['history'][0]],
                               [b['bu'],b['bq'],*b['history'][0]],rtol=1.e-11)
    st.save(out,b)
    print('GPU finished',b['steps'],b['solve_s'],b['peak_GiB'],flush=True)
    field=x[:,0].cpu().numpy()
    a=st.check(g.cfg,g.axes,g.info,field,threads=8)
    b['audit']=a
    b['cpu_pass']=max(a['fp64_u'],a['fp64_q'])<=1.e-8 and a['fixed_max']==0
    st.save(out,b)
    print('independent',a,flush=True)
    assert b['cpu_pass'] and b['passed']
    h=hashlib.sha256()
    with opt.dual_field.open('rb') as f:
        for data in iter(lambda:f.read(2**22),b''):h.update(data)
    assert h.hexdigest()==r['field_sha256']
    dual=np.load(opt.dual_field,mmap_mode='r',allow_pickle=False)
    assert field.shape==dual.shape and field.dtype==dual.dtype
    b['comparison']=dict(**relative_vol(dual,field,g.info['nodal_vol']),denominator='single_lbr',
                         dual_field_sha256=h.hexdigest())
    st.save(out,b)
    print('FINISHED',b['steps'],b['stages_s'],b['comparison'],flush=True)
if __name__=='__main__':main()

