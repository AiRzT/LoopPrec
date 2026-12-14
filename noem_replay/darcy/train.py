"""Retrain the four local operators using the released modules and explicit branch registration."""
from generate import *
import torch
from torch import nn
from src.util.cnn_darcy import CNN
from src.util.deeponet import DeepONet
from src.util.mideeponet import MIDeepONet
import csv,argparse,math
torch.set_num_threads(1)
saved=here/'weights'
def net_for(key):
    width=128 if key=='e' else 150
    def mlp(n):
        return dict(act_fn=[nn.Tanh()]*4,input_size=n,output_size=width,hidden_sizes=[width]*4)
    if key=='e':
        return DeepONet(mlp(80),mlp(2),[width])
    net=MIDeepONet([mlp(3 if key=='d' else 400),mlp(80)],mlp(2),[width])
    if key in 'bc':
        net.branchnet_list[0]=CNN(outputsize=width)
    # The released class stores branches in a plain list. Include them in Adam and state_dict.
    net.branchnet_list=nn.ModuleList(net.branchnet_list)
    return net
def fit(key,epochs,patience,device,graph,stable=False):
    saved=here/('centered' if stable else 'weights')
    seed_i=seed+ord(key)
    torch.manual_seed(seed_i)
    net=net_for(key).to(device)
    file=here/(key+'_local.npz')
    z=dict(np.load(file)) if file.is_file() else sample(key)
    print(key,'data',hashdata(z),flush=True)
    scales={}
    def scaler(a,name,scalar=False):
        v=torch.as_tensor(a,device=device)
        ax=None if scalar else 0
        lo=v[:Ntrain].amin(dim=ax)
        hi=v[:Ntrain].amax(dim=ax)
        if stable:
            oldlo,oldhi=lo,hi
            lo=(oldhi+oldlo)*.5
            hi=lo+(oldhi-oldlo)*.5
        scales[name+'_min']=lo.tolist()
        scales[name+'_max']=hi.tolist()
        assert (hi>lo).all()
        return (v-lo)/(hi-lo)
    T=scaler(z['t'],'branch_input' if key=='e' else 'branch_input2')
    if key!='e': F=scaler(z['features'],'branch_input1')
    XY=scaler(z['xy'],'trunk_input')
    Y=scaler(z['u'],'output',True)
    def forward(idx):
        if key=='e':
            branch=net.branch_net(T[idx])
        else:
            branch=net.branchnet_list[0](F[idx])*net.branchnet_list[1](T[idx])
        return branch@net.trunk_net(XY).T
    def lossfn(pred,y):
        if key!='e':return (pred-y).square().mean()
        return ((pred-y).norm(dim=1)/y.norm(dim=1)).mean()
    @torch.no_grad()
    def evaluate(s):
        p=forward(s)
        y=Y[s]
        shift=scales['output_min']/(scales['output_max']-scales['output_min'])
        err=((p-y).norm(dim=1)/(y+shift).norm(dim=1))*100
        return float(lossfn(p,y)),float(err.mean()),float(err.median()),float(err.max())
    batch=500 if key=='e' else 300
    count=math.ceil(Ntrain/batch)
    use_graph=device=='cuda' and graph
    cuda=device=='cuda'
    lr=(.0002 if stable else .001)
    opt=torch.optim.Adam(net.parameters(),lr=lr,fused=cuda,capturable=use_graph)
    buffer=torch.empty((batch,),device=device,dtype=torch.long)
    def step():
        opt.zero_grad(set_to_none=True)
        pred=forward(buffer)
        loss=lossfn(pred,Y[buffer])
        loss.backward()
        opt.step()
        return loss.detach()
    val=slice(Ntrain,Ntrain+Nval)
    start=perf_counter()
    best=1.e30
    saved.mkdir(parents=True,exist_ok=True)
    path=saved/f'{key}.pt'
    g=None
    nsteps=0
    with (saved/f'{key}_history.csv').open('w',newline='') as h:
        writer=csv.writer(h)
        writer.writerow(['epoch','updates','val_loss','val_mean_rel_pct','val_median_rel_pct','val_max_rel_pct','elapsed_s','saved'])
        for epoch in range(1,epochs+1):
            idx=torch.randperm(Ntrain,device=device)
            if count*batch>Ntrain:idx=torch.cat((idx,idx[:count*batch-Ntrain]))
            for r in idx.reshape(count,batch).unbind():
                buffer.copy_(r)
                if use_graph and nsteps>=count:
                    if g is None:
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            captured=step()
                    g.replay()
                else:step()
                nsteps+=1
            metrics=evaluate(val)
            v=metrics[0]
            if not math.isfinite(v):raise ValueError((epoch,metrics))
            better=v<.99*best
            if better:
                best=v
                best_epoch=epoch
                torch.save(dict(state=net.state_dict(),scales=scales,key=key,epoch=best_epoch,seed=seed_i),path)
            writer.writerow((epoch,nsteps,*metrics,perf_counter()-start,int(better)))
            if epoch==1 or epoch%100==0:
                print(key,epoch,nsteps,'val',v,'err%',metrics[1],'best_epoch',best_epoch,'elapsed',perf_counter()-start)
                h.flush()
            if epoch-best_epoch>=patience or best<1.e-9:break
    train_s=perf_counter()-start
    net.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state'])
    test=evaluate(slice(Ntrain+Nval,None))
    result=dict(panel=key,seed=seed_i,gpu=torch.cuda.get_device_name() if cuda else 'cpu',torch=str(torch.__version__),
                adam_updates=nsteps,adam_lr=lr,centered=stable,epochs=epoch,selected_epoch=best_epoch,patience=patience,max_epochs=epochs,
                stop='patience' if epoch-best_epoch>=patience else ('tol' if best<1.e-9 else 'limit'),
                batch=batch,training_samples=Ntrain,validation_samples=Nval,test_samples=Ntest,
                train_s=train_s,min_validation_loss=best,test_loss=test[0],test_mean_pct=test[1],test_median_pct=test[2],
                test_max_pct=test[3],data_sha256=hashdata(z),state_sha256=sha256(path.read_bytes()).hexdigest())
    (saved/f'{key}.json').write_text(json.dumps(result,indent=2))
    print('done',result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--panels',default='cdbe')
    p.add_argument('--epochs',type=int,default=4000)
    p.add_argument('--patience',type=int,default=1000)
    p.add_argument('--device',default='cuda')
    p.add_argument('--no-graph',action='store_true')
    p.add_argument('--centered',action='store_true')
    args=p.parse_args()
    for key in args.panels:
        if args.device=='cuda':
            s=torch.cuda.Stream()
            with torch.cuda.stream(s):fit(key,args.epochs,args.patience,args.device,not args.no_graph,args.centered)
            s.synchronize()
        else:fit(key,args.epochs,args.patience,args.device,False,args.centered)

