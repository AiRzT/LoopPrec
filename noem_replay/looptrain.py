"""Independent scalar residual network. No NOEM samples or target matrices."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import torch as t
import numpy as np
import time,json,csv
from pathlib import Path
t.set_num_threads(1)
t.manual_seed(64231)
out=Path(__file__).resolve().parent/'loop'
out.mkdir(exist_ok=True)
# 8 x 8 lattice and 64-node chains, heterogeneous conductances including the exterior
def graphs(n):
    i=t.arange(64)
    def sample(n,dim):
        g=t.exp(t.randn(n,dim,64)*.85)
        K=t.zeros(n,64,64)
        for j in range(dim):
            a=1 if j==0 else 8
            mask=(i+a<64)
            if dim==2 and j==0:mask &= i%8!=7
            r=i[mask]
            v=g[:,j,r]
            K[:,r,a+r]=K[:,a+r,r]=-v
            K[:,r,r]+=v;K[:,a+r,a+r]+=v
            boundary=i[~mask]
            K[:,boundary,boundary]+=g[:,j,boundary]
            K[:,63-boundary,63-boundary]+=t.exp(t.randn(n,len(boundary))*.85)
        s=K.diagonal(dim1=1,dim2=2).rsqrt()
        return s[:,:,None]*K*s[:,None,:]
    return t.cat([sample(n,1),sample(n,2)])
class Shared(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.skip=t.nn.Parameter(t.tensor([1.98,-3*.66**2,.66**3]))
        self.W=t.nn.Parameter(t.randn(3,8)*.32)
        self.v=t.nn.Parameter(t.randn(8)*.04)
    def forward(self,z):
        s=z[:,:,0].square().mean(1,keepdim=True).sqrt().clamp_min(1.e-20)
        return z@self.skip+s*((z@self.W/s[:,:,None]).tanh()@self.v)
def loss(net,A,r):
    def apply(v):return (A@v[:,:,None]).squeeze(2)
    init=r.square().sum(1)
    tot=0
    for _ in range(4):
        w=apply(r)
        z=net(t.stack((r,w,apply(w)),2))
        r=r-apply(z)
        tot+=t.log((r.square().sum(1)+1.e-18)/init).mean()
    return tot/4
if __name__=='__main__':
    start=time.perf_counter()
    net=Shared()
    training=graphs(256)
    val=graphs(32)
    b=t.randn(len(val),64)
    opt=t.optim.Adam(net.parameters(),lr=.006)
    best=1.e20
    history=[]
    for step in range(2501):
        A=training[t.randint(len(training),(32,))]
        obj=loss(net,A,t.randn(len(A),64))
        opt.zero_grad();obj.backward();t.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step%25==0:
            with t.no_grad():
                score=float(loss(net,val,b))
                if score<best:
                    best=score
                    params={key:p.detach().numpy().astype(float) for key,p in net.named_parameters()}
                    test=t.randn(2,64,3)
                    np.savez(out/'shared.npz',**params,test=test.numpy(),output=net(test).numpy(),step=step)
                history.append([step,obj.item(),score,best])
    with (out/'training.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['step','loss','validation','best']);w.writerows(history)
    rec=dict(seed=64231,train=512,val=64,nodes=64,loops=4,parameters=sum(z.numel() for z in net.parameters()),best=best,training_s=time.perf_counter()-start)
    print(rec)
    (out/'train.json').write_text(json.dumps(rec,indent=2))

