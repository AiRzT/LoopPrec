"""Run a single physical system on two CUDA devices, from the original column initial state."""
from pathlib import Path
import argparse, gc, hashlib, json, platform, sys, time
import numpy as np
import torch
from parallel import ROOT, st, Slabs, Distributed, solve, now, reset, peak

def join(x):
    return torch.cat([v.to(0) for v in x],dim=2)

def validate(g,case):
    """Before a production run, check the halo, lift, diagonal and both H8 precisions."""
    f=st.Grid(case,g.s,True)
    assert f.stats['dof']==g.stats['dof'] and torch.equal(join(g.mask),f.mask)
    mid=g.xyz[2]//2
    checks={}
    checks['diagonal']=float(((join(g.diag)-f.diag)/f.diag).abs().max())
    checks['weights']=float(((g.W64[0]-f.W64)/f.W64).abs().max())
    gen=torch.Generator(device='cuda:0').manual_seed(20261213)
    for dtype in [torch.complex64,torch.complex128]:
        x=torch.randn(f.shape,dtype=dtype,device='cuda:0',generator=gen)*f.mask
        z=[v.contiguous().to(i) for i,v in enumerate(x.chunk(2,dim=2))]
        ref=f(x)
        y=join(g(z))
        for sl,label in [(slice(None),'all'),(slice(mid-1,mid+1),'interface')]:
            checks[str(dtype)+'_'+label]=float((ref-y)[:,:,sl].norm()/ref[:,:,sl].norm())
    a,b=f.residual(f.initial())
    u,v=g.residual(g.initial())
    checks['initial']=float((a-join(u)).norm()/a.norm())
    np.testing.assert_allclose(b,v,rtol=1e-11)
    if any(not np.isfinite(v) or v>(2e-12 if '128' in k or k=='weights' else 2e-5) for k,v in checks.items()):
        raise ArithmeticError(checks)
    print('reference',checks,flush=True)
    return checks

def check_network(g,case,pc,net):
    f=st.Grid(case,g.s,True)
    ref=st.Hierarchy(net,case,f,True,'packed')
    a,b=f.residual(f.initial())
    r=a*f.W
    fields=[z.contiguous().to(i) for i,z in enumerate(r.chunk(2,2))]
    c=ref.loop.encode(r)
    d=pc.encode(fields)
    lifted=join(pc.apply([z.clone() for z in fields],c))
    orig=r/f.diag+ref.loop.prolong(c)*.25
    orig.addcdiv_(r-f(orig),f.diag,value=.18)
    result=dict(relative_coarse_output=float((c-d).norm()/c.norm()),
                relative_shared_correction=float((lifted-orig).norm()/orig.norm()))
    print('coarse and correction',result,flush=True)
    if not result['relative_shared_correction']<2e-5 or not result['relative_coarse_output']<.025:
        raise ArithmeticError(result)
    return result

def fieldcheck(field,path,info):
    """Compare all nodes and both complex fields, with the same volume weights as the LBR audit."""
    f=Path(path)
    h=hashlib.sha256()
    with f.open('rb') as reader:
        for buf in iter(lambda:reader.read(2**22),b''):h.update(buf)
    if h.hexdigest()!='fe6451c5d5da6c38b732afa9c0d4d4348aa90ec42e574ea0c3bf26463c51803f':
        raise ValueError('AMG field checksum mismatch')
    other=np.load(f,mmap_mode='r',allow_pickle=False)
    assert other.shape==field.shape and other.dtype==field.dtype
    from precision import relative_vol
    out=relative_vol(field,other,info['nodal_vol'])
    assert np.isfinite(list(out.values())).all()
    out.update(denominator='AMG',amg_sha256=h.hexdigest(),nodes=int(info['nodal_vol'].size))
    return out

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('scale',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--validate',action='store_true')
    p.add_argument('--geometry-only',action='store_true')
    p.add_argument('--amg-field',type=Path)
    p.add_argument('--field',type=Path)
    p.add_argument('--cap',type=int,default=12000)
    a=p.parse_args()
    assert torch.cuda.device_count()==2
    if a.out.exists():raise FileExistsError(a.out)
    if (a.validate or a.geometry_only) and a.scale>3:raise ValueError('small grid checks only')
    a.out.parent.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(20261212)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    st.kernel()
    env=dict(gpus=[torch.cuda.get_device_name(i) for i in (0,1)],
             direct_peer=torch.cuda.can_device_access_peer(0,1),torch=torch.__version__,
             cuda=torch.version.cuda,python=platform.python_version(),numpy=np.__version__)
    case=st.ex.bench.sample(-1)[0]
    print('environment',env,'scale',a.scale,flush=True)
    reset()
    t=now()
    g=Slabs(case,a.scale)
    common=now()-t
    print('grid',g.stats,common,flush=True)
    if a.scale==14:assert g.stats['dof']==103050746
    checks=validate(g,case) if a.validate or a.geometry_only else {}
    if a.geometry_only:
        st.save(a.out,checks)
        return
    env['weights_sha256']=hashlib.sha256(st.ex.CP.read_bytes()).hexdigest()
    assert env['weights_sha256']=='94e47670bc99667f66afd688cb2033f09278571f73343db8551facab948e9a5f'
    start=now()
    net=st.ex.configure()
    pc=Distributed(net,g,case)
    setup=now()-start
    setup_peak=peak()
    if a.validate:checks.update(check_network(g,case,pc,net))
    print('setup',setup,setup_peak,flush=True)
    reset()
    start=now()
    solve(pc,4,4,1e-8)
    warm=now()-start
    reset()
    print('starting main solve',flush=True)
    x,row=solve(pc,a.cap,16,1e-8)
    row.update(**g.stats,env=env,method='LBR',storage='packed',seed=-1,common_s=common,
        setup_s=setup,setup_peak=setup_peak,stages_s=common+setup+row['solve_s'],checks=checks,warmup_s=warm,
        h8_cells_per_call=[int(np.prod(np.array(t.xyz)-1)) for t in g.tiles])
    st.save(a.out,row)
    print('GPU finished',row['steps'],row['solve_s'],row['allocated_GiB'],flush=True)
    field=np.concatenate([v[:,0].cpu().numpy() for v in x],axis=1)
    audit=st.check(g.cfg,g.axes,g.info,field,threads=8)
    row['audit']=audit
    row['cpu_pass']=max(audit['fp64_u'],audit['fp64_q'])<=1e-8 and audit['fixed_max']==0
    st.save(a.out,row)
    print('independent',audit,flush=True)
    if not row['passed'] or not row['cpu_pass']:raise ArithmeticError('Failed tolerance')
    if a.field:
        with a.field.open('xb') as stream:np.save(stream,field)
        h=hashlib.sha256()
        with a.field.open('rb') as stream:
            for buf in iter(lambda:stream.read(2**22),b''):h.update(buf)
        row['field_sha256']=h.hexdigest()
        st.save(a.out,row)
    if a.amg_field:
        row['comparison']=fieldcheck(field,a.amg_field,g.info)
        print('AMG comparison',row['comparison'],flush=True)
        st.save(a.out,row)
    print('FINISHED',row['steps'],row['stages_s'],row['accepted'],row['attempts'],flush=True)

if __name__=='__main__':main()

