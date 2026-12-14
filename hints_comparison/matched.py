"""Isolate architecture by replaying the Looped training protocol with a DON core.
This additional model is our own control. It is not the original HINTS network.
"""
from fg import *
import fg,inspect
from realistic_3d import train_realistic_3d as tr
from torch import nn
OUT=HERE/'matched'
class SkipDON(sc.RealisticLoopedMPM3D):
    def __init__(self,base=16):
        nn.Module.__init__(self)
        self.core=BiotDON()
        self.jacobi_skip=nn.Parameter(torch.tensor(.55))
        self.register_buffer('grid',coords(sc.RealisticFlume3DConfig()),persistent=False)
    def encode_material(self,features):
        return self.core.material(features),self.core.basis(self.grid)
    def apply_vcycle(self,x,g):
        return self.jacobi_skip*x+self.core(x,*g)
def load(split,n):
    fields=[]
    for i in range(1,n+1):
        with np.load(TRAIN/f'Freq_{split}_{i}.npz') as f:fields.append(dict(f))
    return {k:torch.as_tensor(np.concatenate([d[k] for d in fields]),device='cuda') for k in fields[0]}

def train():
    setup(20261210)
    OUT.mkdir(exist_ok=True)
    m=sc.BatchedRealisticMPM3D(sc.StretchedMPMGeometry3D(sc.RealisticFlume3DConfig()),torch.device('cuda'))
    # Execute exactly the existing train_freq loop, skipping the unrelated 1-pass
    # fit. Its mini-batches use a dedicated generator reset for each model.
    src=inspect.getsource(tr.train_freq)
    skip='("SinglePass-3D-4x", sp4, False), '
    assert src.count(skip)==1
    ns=dict(vars(tr),RealisticLoopedMPM3D=SkipDON)
    hist=[]
    def val(*a,**kw):
        scv=tr.eval_freq(*a,**kw)
        hist.append({k:float(scv[k]) for k in ['q_pct','u_pct','res_ratio']})
        return scv
    ns['eval_freq']=val
    exec(compile(src.replace(skip,''),'matched_train_freq','exec'),ns)
    train_d,val_d=load('train',56),load('val',8)
    t=n.timestamp()
    _,model=ns['train_freq'](m,train_d,val_d,updates=1400,bs=6,lr=.001)
    elapsed=n.timestamp()-t
    torch.save(model.state_dict(),OUT/'skipdon.pt')
    (OUT/'training.json').write_text(json.dumps(dict(history=hist,seconds=elapsed,skip=float(model.jacobi_skip.detach()),parameters=sum(p.numel() for p in model.parameters()),train_freq_sha256=hashlib.sha256(src.encode()).hexdigest()),indent=2))

def load_model():
    net=SkipDON()
    net.load_state_dict(torch.load(OUT/'skipdon.pt',map_location='cpu',weights_only=True))
    return net.cuda().eval().requires_grad_(False)

def trials(s):
    mode='mg' if s==2 else 'hybrid'
    return [('same_don',mode,'same',w,a,False) for w in (.3,.4) for a in (1.,.25,.0625,.015625)]

def load_models():
    d=models()
    d['same']=load_model()
    return d
@torch.inference_mode()
def test(s):
    nets=load_models()
    rows=[]
    for name in CAL:
        data=make_data(name,s,nets)
        for opt in trials(s):
            info,_,_=solve(data,opt,cap=160 if s==1 else 112)
            rows.append(info)
        del data
        save(rows,f'matched/tune{s}.csv')
        print(s,name,[r['k'] for r in rows if r['case']==name],flush=True)
    fg.options=trials
    configs=fg.pick(rows,s)
    orig={p[0]:p for p in json.loads((HERE/'extended'/f'configs{s}.json').read_text())}
    if s==1:configs.extend([orig['hybrid_loop'],orig['lower_don'],orig['two_j'],orig['three_j'],orig['plain_loop']])
    else:configs.extend([orig['mg_loop'],orig['lower_don'],orig['two_j'],orig['mg_jac'],orig['add_loop']])
    (OUT/f'configs{s}.json').write_text(json.dumps(configs,indent=2))
    print(configs,flush=True)
    fg.DEST=OUT
    fg.models=load_models
    sys.argv=['fg.py',str(s),'--stage','test','--reps','3' if s==1 else '1']
    fg.main()
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    else:test(int(sys.argv[1]))
