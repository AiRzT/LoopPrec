"""A Biot DeepONet adaptation. No authors' weights or test fields used for training."""
from pathlib import Path
import sys, json, hashlib, time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'ablation_4/biot'))
import native as n
from references import check
from native import torch, np, sc, pack, unpack
from torch import nn
import torch.nn.functional as F
TRAIN=ROOT/'reproduction/rebuilt_targets'

def setup(seed=20261213):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def diagonals(m,b,pre):
    mag=torch.stack([pre[k] for k in ('du','dv','dw','dp')])
    vol=b['vol_mp']
    diff=m._p2g(vol*b['kr_mp'],m.gx2+m.gy2+m.gz2)
    stor=b['mp_num'][:,None]*m._p2g(vol,m.N2)
    dc=mag.to(torch.complex64)
    dc[3]=torch.where(b['flu_free'],torch.complex(diff,stor).view_as(mag[3]),1.)
    return mag,dc

def coords(cfg):
    x,y,z=[torch.tensor(2*(v-v[0])/(v[-1]-v[0])-1,dtype=torch.float32,device='cuda') for v in sc.build_stretched_nodes_1d(cfg)]
    return torch.stack(torch.meshgrid(z,y,x,indexing='ij'),dim=-1).reshape(-1,3)

class BiotDON(nn.Module):
    """Shared coordinate trunk; eight outputs. Branch linear in scaled residual
    at a fixed material, with a separate material encoder. Residual homogeneity
    implements the input/output RMS scaling analytically."""
    def __init__(self):
        super().__init__()
        self.material=nn.Sequential(nn.Conv3d(13,16,3,2,1),nn.GELU(),nn.Conv3d(16,24,3,2,1),
                    nn.GELU(),nn.Conv3d(24,16,3,2,1),nn.Tanh())
        self.rhs=nn.Sequential(nn.Conv3d(8,16,3,2,1,bias=False),nn.Conv3d(16,24,3,2,1,bias=False),
                    nn.Conv3d(24,16,3,2,1,bias=False))
        self.project=nn.Sequential(nn.Flatten(),nn.Linear(480,512,bias=False),nn.Linear(512,512,bias=False))
        self.trunk=nn.Sequential(nn.Linear(15,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,64))
    def basis(self,c):
        f=torch.cat((c*np.pi,c*2*np.pi),dim=1)
        return self.trunk(torch.cat((c,f.sin(),f.cos()),dim=1))
    def forward(self,r,gate,T):
        a=self.project(self.rhs(r)*(1+gate))
        return (a.view(-1,64)@T.T).reshape_as(r)

def samples(split,N):
    """Make exact residual-to-error labels from physical frequency solutions,
    at several stages of Jacobi relaxation. Inputs use homogeneous error BC."""
    m=sc.BatchedRealisticMPM3D(sc.StretchedMPMGeometry3D(sc.RealisticFlume3DConfig()),torch.device('cuda'))
    feats=[]; pairs=[]; masks=[]
    for first in range(1,N+1,8):
        ds=[]
        for i in range(first,first+8):
            with np.load(TRAIN/f'Freq_{split}_{i}.npz') as f:ds.append(dict(f))
        b={k:torch.as_tensor(np.concatenate([d[k] for d in ds]),device='cuda') for k in ds[0]}
        pre=m.precompute_batch(b)
        feats.append(pre['static_feats'])
        mask=torch.stack([b[k] for k in sc.FREE])
        mag,dc=diagonals(m,b,pre)
        e=torch.stack([b[k] for k in 'uvwq'])
        e[3]-=b['q_col']
        e=e*mask
        masks.append(mask.permute(1,0,2,3,4).repeat_interleave(2,dim=1))
        states=[]
        for k in range(97):
            r=torch.stack(m.apply_operator(*e,b))*mask
            if k in [0,1,2,4,9,14,24,48,96]:
                y=pack(e)
                rms=y.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-10)
                states.append(torch.stack((pack(r/mag)/rms,y/rms),1))
            e=e-.30*(r/dc)
        pairs.append(torch.stack(states,1))
    return torch.cat(feats),torch.cat(pairs),torch.cat(masks)

def loss(model,d,c,i,j,phase):
    feat,pairs,masks=d
    p=pairs[i,j]
    if phase:
        # Random complex phase augmentation; the underlying system is complex linear.
        theta=torch.rand(len(p),device=p.device).view(-1,1,1,1,1,1)*(2*np.pi)
        a,b=p[:,:,::2],p[:,:,1::2]
        p=torch.stack((a*theta.cos()-b*theta.sin(),a*theta.sin()+b*theta.cos()),3).reshape_as(p)
    x,y=p.unbind(1)
    pred=model(x,model.material(feat[i]),model.basis(c))*masks[i]
    errs=[(a-b).square().flatten(1).sum(1)/b.square().flatten(1).sum(1).clamp_min(1e-5) for a,b in zip(pred.split([6,2],1),y.split([6,2],1))]
    return torch.stack(errs,1)

def train():
    setup()
    t=n.timestamp()
    d=samples('train',56)
    val=samples('val',8)
    c=coords(sc.RealisticFlume3DConfig())
    model=BiotDON().cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=1.e-3,weight_decay=2e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,1400,eta_min=5.e-5)
    history=[]
    best=float('inf')
    meta=dict(seed=20261213,parameters=sum(p.numel() for p in model.parameters()),train=56,val=8,updates=1400,bs=6,
        stages=[0,1,2,4,9,14,24,48,96],sampling_s=n.timestamp()-t,history=history)
    print(meta,flush=True)
    for step in range(1,1401):
        i=torch.randint(56,(6,),device='cuda')
        j=torch.randint(9,(6,),device='cuda')
        optim.zero_grad(set_to_none=True)
        z=loss(model,d,c,i,j,True).mean()
        z.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        scheduler.step()
        if step==1 or step%100==0:
            with torch.inference_mode():
                i=torch.arange(8,device='cuda')
                v=torch.stack([loss(model,val,c,i,torch.full_like(i,j),False) for j in range(9)])
                value=float(v.mean())
                if value<best:
                    best=value
                    meta['best_step']=step
                    torch.save(model.state_dict(),HERE/'biot_don.pt')
                history.append(dict(step=step,batch=float(z),val=value,val_median_relative_u_q=v.sqrt().flatten(0,1).median(dim=0).values.tolist(),elapsed_s=n.timestamp()-t))
                print(history[-1],flush=True)
    (HERE/'training.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':train()
