"""Same-grid stationary HINTS-style schedules on four-field complex Biot."""
from don import HERE,ROOT,n,torch,sc,pack,unpack,np,setup,diagonals,coords,BiotDON,json,TRAIN,check
import csv, sys, itertools, math, hashlib
NAMES=n.CASES[3:]
DEV=['val'+str(i) for i in range(1,9)]

def case(name):
    if name not in DEV:return n.get_case(name)
    with np.load(TRAIN.parent/'inputs/Freq_val.npz') as f:
        d={k:f[k][int(name[3:])-1] for k in f.files}
    g=sc.StretchedMPMGeometry3D(sc.RealisticFlume3DConfig())
    d['log10k_grid']=(g.x_cells_1d,g.y_cells_1d,g.z_cells_1d,d['log10k'])
    return d

def models():
    setup()
    loop=n.load_models()[0]
    don=BiotDON()
    don.load_state_dict(torch.load(HERE/'biot_don.pt',map_location='cpu',weights_only=True))
    don=don.cuda().eval().requires_grad_(False)
    return {'loop':loop,'don':don}

def correction(kind,net,m,b,pre,mag):
    if kind=='don':
        gate=net.material(pre['static_feats'])
        T=net.basis(coords(m.cfg))
        def don(r):return unpack(net(pack(r/mag),gate,T),b)
        return don
    gates=net.encode_material(pre['static_feats'])
    def loop(r):
        a=pack(r/mag)
        rms=a.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-20)
        return unpack(rms*net.apply_vcycle(a/rms,gates),b)
    return loop

def combined(names):
    ss=[sc.build(1,case(name))[1] for name in names]
    m=ss[0][0]
    b={k:torch.cat([s[1][k] for s in ss],0) for k in ss[0][1]}
    mask=torch.stack([b[k] for k in sc.FREE])
    x,rhs,W=[torch.cat([s[k] for s in ss],1) for k in (2,3,4)]
    def apply(v):return torch.stack(m.apply_operator(*v,b))*mask
    return m,b,x,rhs,W,apply

def batch_run(nets,names,params,calib=False):
    m,b,x0,rhs,W,apply=combined(names)
    pre=m.precompute_batch(b)
    mag,dc=diagonals(m,b,pre)
    fns={k:correction(k,net,m,b,pre,mag) for k,net in nets.items()}
    out=[]
    mask=torch.stack([b[k] for k in sc.FREE])
    if not calib:scores=[n.make_score(s,case(s),mask[:,j:j+1]) for j,s in enumerate(names)]
    for p in params:
        tag,kind,period,w,a=p
        x=x0.clone()
        r=rhs-apply(x)
        for k in range(1,(64 if calib else 256)+1):
            if period and k%period==0:x+=a*fns[kind](r)
            else:x+=w*(r/dc)
            r=rhs-apply(x)
            if k not in ([64] if calib else [16,32,64,128,256]):continue
            ru,rq=[v.flatten(2).norm(dim=(0,2)).cpu().numpy() for v in ((r/W)[:3],(r/W)[3:])]
            err=np.nan_to_num(np.maximum(ru,rq),nan=np.inf)
            if calib:
                out.append(dict(tag=tag,kind=kind,period=period,omega=w,alpha=a,
                    objective=float(np.mean(np.log10(np.maximum(err,1e-16)))),median=float(np.median(err)),maximum=float(np.max(err))))
            else:
                for j,s in enumerate(names):
                    score=scores[j](x[:,j:j+1]) if err[j]<1e6 else dict(q_pct=np.inf,u_pct=np.inf)
                    out.append(dict(case=s,tag=tag,kind=kind,period=period,omega=w,alpha=a,step=k,
                        networks=k//period if period else 0,matvecs=k+1,ru=ru[j],rq=rq[j],
                        q_pct=score['q_pct'],u_pct=score['u_pct']))
    return out
def save(rows,path):
    with (HERE/path).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys())
        wr.writeheader();wr.writerows(rows)

@torch.inference_mode()
def main():
    nets=models()
    pars=[('jac','jac',0,w,0.) for w in (.2,.3,.4,.5,.6,2/3)]
    pars+=[('loop','loop',1,0.,a) for a in (.125,.25,.375,.5,.75,1.)]
    pars+=[('h_'+kind,kind,p,w,a) for kind,p,w,a in itertools.product(('don','loop'),(2,3,5,10,15,25),(.2,.3,.4,.6),(.25,.5,1.))]
    vals=batch_run(nets,DEV,pars,True)
    save(vals,'periodic_search.csv')
    chosen=[]
    for tag in ('jac','loop','h_don','h_loop'):
        i=min((i for i,p in enumerate(pars) if p[0]==tag),key=lambda i:vals[i]['objective'])
        chosen.append(pars[i])
        print(vals[i],flush=True)
    chosen.extend([('loop_old','loop',1,0.,.25),('h_don25','don',25,.3,1.)])
    out=[]
    for group in [NAMES[:12],NAMES[12:]]:
        out+=batch_run(nets,group,chosen)
        save(out,'periodic.csv')
        print('done',group[0],flush=True)
if __name__=='__main__':main()
