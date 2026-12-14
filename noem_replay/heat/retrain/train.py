"""Full-batch Cartesian-product DeepONet training using the upstream network class."""
from pathlib import Path
import os,sys,json,hashlib,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]/'ncs_paper_compare/noem/upstream'))
os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import numpy as np
import torch
from src.util.deeponet import DeepONet

def network():
    def cfg(k):return dict(input_size=k,act_fn=[torch.nn.Tanh() for _ in range(4)],hidden_sizes=[64]*4,output_size=64)
    m=DeepONet(cfg(64),cfg(2),[64])
    m.config.update(branch_input_min=[0.]*64,branch_input_max=[1.]*64,
                    trunk_input_min=[.4,.4],trunk_input_max=[.8,.8],output_min=[0.],output_max=[1.])
    return m
def load(tag='plain'):
    m=network()
    m.load_state_dict(torch.load(D/(tag+'.pt'),map_location='cpu',weights_only=True))
    return m.eval().requires_grad_(False)
def factor(x):
    return (1-x[:,0]**2)*(1-x[:,1]**2)
def fit(tag,limit=1000000):
    assert tag in ('plain','hc')
    seed=20261214+int(tag=='hc')
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':torch.cuda.set_per_process_memory_fraction(.12)
    def vec(x):return torch.tensor(x,dtype=torch.float32,device=dev)
    with np.load(D/'gp_fem.npz') as d:
        bc=vec(d['bc'])
        pts=vec((d['xy']-.4)/.4)
        y=vec(d['bc']@d['transfer'].T)
        edge=d['edge']
    def pred(net,x):return net.branch_net(x)@net.trunk_net(pts).T
    shift=torch.zeros_like(y)
    scale=torch.ones_like(pts[:,0])
    if tag=='hc':
        shift=pred(load().to(dev),bc)
        shift[:,edge]=bc
        scale=factor(pts)
        scale[edge]=0
    target=y-shift
    net=network().to(dev)
    opt=torch.optim.Adam(net.parameters(),lr=.001,fused=dev=='cuda')
    def loss(s):return ((pred(net,bc[s])*scale-target[s])**2).mean()
    info=dict(checkpoint=tag,seed=seed,train=5000,val=500,test=500,lr=.001,patience=1000,
              epoch_limit=limit,torch=str(torch.__version__),device=(torch.cuda.get_device_name() if dev=='cuda' else 'cpu'),
              parameters=sum(p.numel() for p in net.parameters()))
    print(info,flush=True)
    start=time.perf_counter();best=float('inf');best_ep=0
    with (D/(tag+'_history.csv')).open('w') as f:
        print('epoch,train_mse_before_step,val_mse,best_val_mse,best_epoch,elapsed_s',file=f)
        for ep in range(1,limit+1):
            opt.zero_grad(set_to_none=True)
            score=loss(slice(5000))
            score.backward();opt.step()
            with torch.no_grad():
                val=loss(slice(5000,5500)).item()
                if val<best:
                    best=val;best_ep=ep
                    state={k:v.detach().clone() for k,v in net.state_dict().items()}
                if ep%100==0 or ep==1 or ep-best_ep>=1000:
                    rec=(ep,score.item(),val,best,best_ep,time.perf_counter()-start)
                    print(*rec,file=f,sep=',',flush=True)
                    if ep%500==0 or ep==1:print(*rec,flush=True)
                if ep-best_ep>=1000:break
    elapsed=time.perf_counter()-start
    saved=D/(tag+'.pt')
    torch.save({k:v.cpu() for k,v in state.items()},saved)
    net=load(tag).to(dev)
    with torch.no_grad():
        m=pred(net,bc[5500:])*scale+shift[5500:]
        err=m-y[5500:]
        score=100*err.norm(dim=1)/y[5500:].norm(dim=1)
        test=dict(test_mean_pct=score.mean().item(),test_p95_pct=score.quantile(.95).item(),
                  test_frob_pct=(100*err.norm()/y[5500:].norm()).item(),
                  test_edge_max_abs=err[:,edge].abs().max().item())
    info.update(test,epochs=ep,best_val_mse=best,best_epoch=best_ep,elapsed_s=elapsed,
                stop='patience' if ep-best_ep>=1000 else 'limit',weights_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),
                peak_MB=torch.cuda.max_memory_allocated()/1.e6 if dev=='cuda' else 0.)
    (D/(tag+'.json')).write_text(json.dumps(info,indent=2))
    print(info,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:fit(tag)

