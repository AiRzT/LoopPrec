"""Direction quality on identical residuals. Diagnostic projections never used in solvers."""
from periodic import *
def projection(d,e):
    m=d.shape[1]
    d=d.transpose(0,1).reshape(m,-1).to(torch.complex128)
    e=e.transpose(0,1).reshape(m,-1).to(torch.complex128)
    dot=(d.conj()*e).sum(1)
    den=(d.abs().square().sum(1)*e.abs().square().sum(1)).clamp_min(1e-40)
    return (100*dot.abs().square()/den).cpu().numpy()
@torch.inference_mode()
def main():
    nets=models()
    if (HERE/'matched/skipdon.pt').exists():
        from matched import load_model
        nets['same']=load_model()
    rows=[]
    for names in [NAMES[:12],NAMES[12:]]:
        m,b,x,rhs,W,A=combined(names)
        free=torch.stack([b[k] for k in sc.FREE])
        pre=m.precompute_batch(b)
        mag,dc=diagonals(m,b,pre)
        fns={k:correction(k,net,m,b,pre,mag) for k,net in nets.items()}
        fns['jac']=lambda r:r/dc
        refs=[]
        for s in names:
            with np.load(ROOT/'ablation_4/biot/refs'/f'{s}.npz') as f:refs.append(f['x'])
        ref=torch.as_tensor(np.stack(refs,axis=1),device='cuda').to(x.dtype)
        uf=(ref*free).flatten(2)
        bu=uf[:3].norm(dim=(0,2));bq=uf[3].norm(dim=1)
        weights=torch.stack([bu,bu,bu,bq]).view(4,-1,1,1,1)
        for i in range(25):
            r=rhs-A(x)
            if i in (0,1,9,24):
                for name,fn in fns.items():
                    z=fn(r)
                    rho=projection(A(z)/W,r/W)
                    eta=projection(z/weights,((ref-x)*free)/weights)
                    for j,s in enumerate(names):
                        rows.append(dict(case=s,prior_jac=i,method=name,residual_sq_removable_pct=rho[j],
                                         field_sq_removable_pct=eta[j]))
            x=x+.3*(r/dc)
    save(rows,'directions.csv')
if __name__=='__main__':main()
