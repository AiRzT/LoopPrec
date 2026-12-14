"""Full-parameter Looped fine-tuning plus two material-conditioned neural preconditioners."""
from models import *
import csv,json,time,hashlib,random,argparse,gc
now=en.now
DATA=ROOT/'reproduction/inputs'
def pairs(split,tiny):
    with np.load(DATA/f'Freq_{split}.npz') as f:
        rows=[{k:f[k][i] for k in f.files} for i in range(len(f['xc']))]
    avail=[i for i,c in enumerate(rows) if c['has_pipe'] and np.ptp(c['log10k'])>.01]
    if tiny:avail=avail[:2]
    for j,i in enumerate(avail):
        for k in range(3):
            mode=list(pr.PROFILES)[(j+3*k)%9]
            yield dict(rows[i],index=i,stress=mode)

def probe(g,j):
    size=g.shape[-3:]
    low=torch.randn(1,8,*[max(2,n//(2+j%3)) for n in size],device='cuda')
    w=F.interpolate(low,size=size,mode='trilinear',align_corners=False)[0]
    e=torch.complex(w[:4],w[4:]).unsqueeze(1)
    e=e+.15*torch.randn_like(e)
    e[:3]*=.08
    return e*g.mask

def adjoint(g):
    x=(torch.randn(g.shape,device='cuda',dtype=torch.complex128)*g.mask).requires_grad_()
    h=torch.randn_like(x)*g.mask
    a=H8.apply(x,g)
    ah,=torch.autograd.grad(a,x,h)
    y=torch.vdot(a.flatten(),h.flatten())
    z=torch.vdot(x.flatten(),ah.flatten())
    gap=float((y-z).abs()/y.abs())
    assert gap<1.e-10,gap
    return gap

def stage(split,tiny):
    times=dict(grid_probes=0.,slow_targets=0.,validation_check=0.)
    out=[]; keys=[];tests={}
    for j,c in enumerate(pairs(split,tiny)):
        t=now()
        g=prepare(Grid(c,1))
        assert g.mask.dtype==torch.bool
        g.feats=g.static()
        g.force=g.raw_residual(g.initial()).to(torch.complex64)
        e=probe(g,j)
        g.source=g(e)
        g.noise=torch.randn_like(e)*g.mask*g.W
        times['grid_probes']+=now()-t
        t=now()
        if c['stress'] not in tests:tests[c['stress']]=adjoint(g)
        times['validation_check']+=now()-t
        t=now()
        g.targets=[]
        for name in ('bottom_j12','gmg'):
            pc,_=en.make_pc(g,name,{})
            er=e-pc(g.source)
            er=er*g.mask
            g.targets.append((er,g(er)))
            del pc
        times['slow_targets']+=now()-t
        out.append(g)
        keys.append((int(c['index']),c['stress']))
        if j%30==0:print(split,j,c['stress'],times,flush=True)
    return out,dict(keys=keys,times=times,adjoint=tests)

def ratio(y,x):
    return (y.abs().square().sum()+1.e-25)/(x.abs().square().sum()+1.e-25)
def balance(y,x):
    return .5*(ratio(y[:3],x[:3]).log()+ratio(y[3:],x[3:]).log())
def loss(g,net,name,k):
    if name=='slow':
        e,r=g.targets[k%2]
        a=en.pack(r/g.diag)
        rms=a.square().mean().sqrt().clamp_min(1.e-20)
        z=en.unpack(rms*net.apply_vcycle(a/rms,net.encode_material(g.feats)),g.b)
        d=e-.25*z
        # Keep supervision on slow components while discouraging high-frequency pollution.
        return .75*balance(d,e)+.25*balance(mat(g,d),r)
    block=name=='schur'
    r=(g.force,g.noise,g.source,g.targets[0][1])[k%4]
    coeff=weights(g,net,block)
    x=apply_stages(g,r,coeff,block)
    d=r-mat(g,x)
    # A scale-free normalized true residual objective; block branch adds an error proxy.
    obj=ratio(d/g.W,r/g.W).log()
    if block:
        obj=.5*obj+.5*balance(d*g.jinv,r*g.jinv)
    return obj

def fit(net,name,data,val,folder,tiny):
    t=now()
    seed=1214
    rng=random.Random(seed)
    torch.manual_seed(seed)
    net.train().requires_grad_(True)
    pars=list(net.parameters())
    init=[p.detach().clone() for p in pars]
    optim=torch.optim.AdamW(pars,lr=7.e-5 if name=='slow' else .003,weight_decay=1.e-5)
    epochs=2 if tiny else 8
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,len(data)*epochs,eta_min=1.e-6)
    best=float('inf'); log=[]
    with (folder/(name+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['epoch','updates','train_objective','validation_objective','elapsed_s','gradient_max'])
        for epoch in range(epochs+1):
            net.train()
            v=[]; gradients=[]
            if epoch:
                order=list(range(len(data)));rng.shuffle(order)
                for j in order:
                    optim.zero_grad(set_to_none=True)
                    value=loss(data[j],net,name,j+epoch-1)
                    value.backward()
                    norm=nn.utils.clip_grad_norm_(pars,.5,error_if_nonfinite=True)
                    optim.step();sched.step()
                    gradients.append(norm.detach())
                    v.append(value.detach())
            net.eval()
            with torch.no_grad():
                score=float(torch.stack([loss(g,net,name,k) for g in val for k in range(2 if name=='slow' else 4)]).mean())
                delta=float(sum((x-y).square().sum() for x,y in zip(pars,init)).sqrt())
            assert np.isfinite(score),score
            if epoch and score<best:
                best=score;selected=epoch;change=delta
                torch.save(net.state_dict(),folder/(name+'.pt'))
            row=[epoch,len(v)*epoch,float(torch.stack(v).mean()) if v else None,score,now()-t,
                 float(torch.stack(gradients).max()) if gradients else None]
            writer.writerow(row);f.flush();log.append(row)
            print(name,epoch,score,round(row[-2],2),delta,flush=True)
    return dict(name=name,updates=epochs*len(data),epoch=selected,initial=log[0][3],best=best,
                parameters=sum(p.numel() for p in pars),l2_change=change,train_validation_s=now()-t,
                sha256=hashlib.sha256((folder/f'{name}.pt').read_bytes()).hexdigest())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tiny',action='store_true')
    p.add_argument('--folder')
    a=p.parse_args()
    dest=HERE/(a.folder or ('smoke' if a.tiny else 'weights'))
    dest.mkdir(exist_ok=True)
    if not a.tiny and any(dest.glob('*.pt')):raise FileExistsError('Choose a new --folder')
    t=time.perf_counter()
    net=en.source.load_models()['loop']
    torch.manual_seed(1214);np.random.seed(1214)
    torch.backends.cudnn.allow_tf32=False
    init=now()
    data,train=stage('train',a.tiny)
    val,valid=stage('val',a.tiny)
    meta=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
              initial_s=init-t,train=train,val=valid,results=[])
    def save():
        meta['wall_s']=time.perf_counter()-t
        (dest/'training.json').write_text(json.dumps(meta,indent=2))
    save()
    for name in ['slow','schur','contract']:
        torch.manual_seed(1214)
        model=net if name=='slow' else Controller(name=='schur').cuda()
        row=fit(model,name,data,val,dest,a.tiny)
        meta['results'].append(row)
        save()
    print('complete',meta['wall_s'])
if __name__=='__main__':main()
