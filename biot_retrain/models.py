"""Three trainable bottom-grid maps. Only coefficient predictions are cached."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'biot_stress'))
from backend import Grid, en, pr, fg, torch, np, verify
from torch import nn
from torch.nn import functional as F

class H8(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,g):
        ctx.grid=g
        return g(x)
    @staticmethod
    def backward(ctx,h):
        g=ctx.grid
        c=float(g.info['me_num'])
        z=h.conj_physical()*g.mask
        z[3]*=-1j*c
        v=g(z).conj_physical()
        v[3]*=-1j/c
        return v,None

def mat(g,x):
    return H8.apply(x,g) if x.requires_grad else g(x)

def features(g):
    p=pr.meta(g.cfg,g.info)
    a=[np.log10(p[k]) for k in ['lam_star','contrast','az','mp','me','coupling_ratio']]
    a=np.array(a)/np.array([3,10,4,4,4,3])
    return torch.as_tensor(a,dtype=torch.float32,device='cuda')

class Controller(nn.Module):
    """One six-input conditioning network per algorithm. No test-time fitting."""
    def __init__(self,block):
        super().__init__()
        self.block=block
        self.f=nn.Sequential(nn.Linear(6,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),
                             nn.Linear(48,(6 if block else 12)*2*3))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)
    def forward(self,feat):
        return self.f(feat).view(-1,2,3)

def prepare(g):
    g.feat=features(g)
    ratio=float(g.info['me_num']/g.info['mp_num']/(g.cfg.lam_star+2))
    d=g.dc[3:]
    g.sp=torch.complex(d.real,d.imag*(1+ratio)).reciprocal()
    return g

def weights(g,net,block):
    if net is None:
        h=torch.zeros(6 if block else 12,2,3,device=g.dc.device)
    else:h=net(g.feat)
    base=h.new_tensor([.38,.58] if block else [.3,.3])
    w=torch.complex(base*(1+.92*torch.tanh(h[:,:,0])),.18*torch.tanh(h[:,:,1]))
    mom=.80*torch.tanh(h[:,:,2])
    if block:
        u=w[:,0,None,None,None,None,None]*g.jinv[:3]
        q=w[:,1,None,None,None,None,None]*g.sp
        return list(zip(u.unbind(),q.unbind(),mom[:,0].unbind(),mom[:,1].unbind()))
    fields=[0,0,0,1]
    a=w[:,fields,None,None,None,None]*g.jinv
    b=mom[:,fields,None,None,None,None]
    return list(zip(a.unbind(),b.unbind()))

def apply_stages(g,r,coeff,block):
    if block:
        u=q=du=dq=None
        for a,b,mu,mq in coeff:
            if u is None:
                u=du=a*r[:3]
                q=torch.zeros_like(r[3:])
            else:
                du=a*(r[:3]-mat(g,torch.cat((u,q)))[:3])+mu*du
                u=u+du
            d=b*(r[3:]-mat(g,torch.cat((u,q)))[3:])
            dq=d if dq is None else d+mq*dq
            q=q+dq
        return torch.cat((u,q))
    x=dx=coeff[0][0]*r
    for a,b in coeff[1:]:
        dx=a*(r-mat(g,x))+b*dx
        x=x+dx
    return x

def load():
    nets=en.load_nets()
    import copy
    for name in ['slow','schur','contract']:
        if name=='slow': net=copy.deepcopy(nets['loop'].model)
        else:net=Controller(name=='schur').cuda()
        net.load_state_dict(torch.load(HERE/'weights'/f'{name}.pt',map_location='cuda',weights_only=True))
        net.eval().requires_grad_(False)
        nets[name]=en.optimized(net,'fast') if name=='slow' else net
    return nets

def make_pc(g,tag,nets):
    if tag=='slow':
        return en.make_pc(g,'bottom',{'loop':nets[tag]})
    if tag not in ('schur','fixed_schur','contract'):return en.make_pc(g,tag,nets)
    block=tag!='contract'
    levels=[g]
    while levels[-1].s>1:levels.append(Grid(g.case,(levels[-1].s+1)//2))
    moves=[en.strict.transfer(a,b) for a,b in zip(levels,levels[1:])]
    m=prepare(levels[-1])
    coeff=weights(m,nets.get(tag),block)
    def j2(x,r):
        z=.3*(r*x.jinv)
        return z+.3*((r-x(z))*x.jinv)
    def cycle(r,i=0):
        if i==len(moves):return apply_stages(m,r,coeff,block)
        x,move=levels[i],moves[i]
        z=j2(x,r)
        z=z+move(cycle(move(r-x(z),True),i+1),False)
        return z+j2(x,r-x(z))
    return cycle,dict(levels=[x.s for x in levels],network_per_it=0,network_at_setup=int(tag!='fixed_schur'))
