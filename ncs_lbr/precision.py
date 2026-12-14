"""Continue the same 14x problem to 1e-10, auditing both states independently."""
import argparse, hashlib
import numpy as np
import torch
import strict as st

def compression_test(net,case,s=2):
    g=st.Grid(case,s)
    pc=st.Hierarchy(net,case,g,True,'packed')
    h,_=g.residual(g.initial())
    V=torch.empty(17,h.numel(),dtype=h.dtype,device='cuda')
    z=st.Packed(V,pc)
    k,H,y=st.arnoldi(h,V,z,pc,1e-12)
    ref=torch.stack([z.apply(V[j].view_as(h)*g.W,z.coarse[j].view(4,1,20,12,40)).flatten()
                     for j in range(k)])
    checks=[]
    for a in (y,np.random.default_rng(9042).normal(size=k)+1j*np.random.default_rng(9043).normal(size=k)):
        r=st.combine(ref,a,h)
        u=z.reconstruct(a)
        checks.append([float((u[sl]-r[sl]).norm()/r[sl].norm()) for sl in (slice(3),3)])
    assert np.max(checks)<1e-5,checks
    return dict(relative_errors=checks,full_Z_bytes=ref.nbytes,packed_Z_bytes=z.coarse.nbytes,k=k)

def relative_vol(old,new,weights):
    # Independent complex fields. Sum squared moduli with nodal volume weights.
    w=weights.reshape(-1)
    num,den=np.zeros(4),np.zeros(4)
    for d in range(4):
        a,b=old[d].reshape(-1),new[d].reshape(-1)
        for begin in range(0,len(w),2**20):
            sl=slice(begin,begin+2**20)
            num[d]+=np.dot(w[sl],np.abs(a[sl]-b[sl])**2)
            den[d]+=np.dot(w[sl],np.abs(b[sl])**2)
    return dict(rel_u=float(np.sqrt(num[:3].sum()/den[:3].sum())),rel_q=float(np.sqrt(num[3]/den[3])))


@torch.inference_mode()
def main():
    root=st.HERE/'results'
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=st.Path,default=root/'g14')
    p.add_argument('--out',type=st.Path,default=root/'polished')
    opt=p.parse_args()
    f=opt.source/'g14_case-1_packed_lbr_r1.npy'
    name=f.stem
    old_meta=st.json.loads(f.with_suffix('.json').read_text())
    assert old_meta['cpu_pass'] and old_meta['seed']==-1
    opt.out.mkdir(exist_ok=False,parents=True)
    net=st.ex.configure()
    case=st.ex.bench.sample(-1)[0]
    data=compression_test(net,case)
    print('packed history tests',data,flush=True)
    st.save(opt.out/'packing.json',data)
    torch.cuda.empty_cache()
    t=st.ex.now()
    g=st.Grid(case,14)
    g.stats.update(seed=-1,common_s=st.ex.now()-t)
    assert g.stats['dof']==old_meta['dof']
    print(g.stats,flush=True)
    t=st.ex.now()
    pc=st.Hierarchy(net,case,g,True,'packed')
    setup=st.ex.now()-t
    old=np.load(f,mmap_mode='c')
    assert old.dtype==np.complex128 and old.shape==g.shape[:1]+g.shape[2:]
    initial=st.gpu(old).view(g.shape)
    x,row=st.run(pc,'lbr',16,6000,1.e-10,False,True,initial=initial)
    row.update(**g.stats,rep=1,order=0,setup_s=setup,initial_file=f.name,
               prior_steps=old_meta['steps'],prior_s=old_meta['solve_s'])
    st.save(opt.out/(name+'.json'),row)
    print('stricter solve',row['steps'],row['solve_s'],row['u'],row['q'],flush=True)
    field=x[:,0].cpu().numpy()
    row['audit']=audit=st.check(g.cfg,g.axes,g.info,field,threads=5)
    row['cpu_pass']=max(audit['fp64_u'],audit['fp64_q'])<=row['tol']
    row['field_change']=relative_vol(old,field,g.info['nodal_vol'])
    print('independent',audit,row['field_change'],flush=True)
    np.savez_compressed(opt.out/(name+'.npz'),**st.samples(g,field))
    target=opt.out/f.name
    with target.open('xb') as stream:
        np.save(stream,field)
    with target.open('rb') as stream:
        row['npy_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
    st.save(opt.out/(name+'.json'),row)
    assert row['cpu_pass'] and row['passed']
    print('complete',row['npy_sha256'],flush=True)

if __name__=='__main__':
    main()

