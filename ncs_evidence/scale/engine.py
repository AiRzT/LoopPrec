"""Common mixed precision solver, on the same matrix-free harmonic H8 system."""
from pathlib import Path
import sys,os,json,csv,gc,ctypes as ct, time,hashlib
from functools import lru_cache
import numpy as np
import torch
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path[:0]=[str(R),str(R/'hints_comparison'),str(R/'ncs_lbr'),str(R/'ncs_neuron'),str(R/'ncs_round2/gpu')]
import matched as source
from periodic import case,pack,unpack,coords,sc
import operator_h8 as h8
import cpu_check
import strict
from ncs_amg import adapter
import mg
from backbone import optimized
from types import SimpleNamespace
now=sc.now
gpu=h8.gpu
if os.name=='nt':
    @lru_cache(None)
    def _gpu():
        fn=ct.CDLL(str(D/'compiled/h8.dll')).apply_h8
        fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*5+[ct.c_double]*3+[ct.c_void_p]*3
        fn.restype=ct.c_int
        return fn
    @lru_cache(None)
    def _cpu():
        fn=ct.CDLL(str(D/'compiled/check.dll')).biot_check
        def ptr(t):return np.ctypeslib.ndpointer(dtype=t,flags=('C_CONTIGUOUS','ALIGNED'))
        real,cplx,integer,mask=map(ptr,(np.float64,np.complex128,np.int64,np.bool_))
        fn.argtypes=([ct.c_int]*4+[ct.c_int64]+[ct.c_double]*3+[real]*5+[cplx]*3+
                     [integer,real,real]+[mask]*4+[cplx,cplx,real])
        fn.restype=None
        return fn
    h8.kernel=_gpu
    cpu_check._kernel=_cpu

class Grid(h8.Grid):
    def __init__(self,c,s):
        super().__init__(c,s,refine=False)
        self.b=dict(zip(sc.FREE,self.mask.unbind(0)))
        self.case=c
        self.batch=SimpleNamespace(cfg=self.cfg)
        # Preserve the complex phase of the pressure diagonal for Jacobi.
        d=torch.zeros((5,*self.shape[1:]),device='cuda')
        self.launch(2,d,d)
        self.dc=self.diag.to(torch.complex64)
        self.dc[3]=torch.where(self.mask[3],torch.complex(d[3],d[4]),1.)
        self.jinv=self.dc.reciprocal()
    def static(self):
        """Same 13 static channels as precompute_batch; no stored particle connectivity."""
        nx,ny,nz=self.xyz
        base=self.info
        v=gpu(base['nodal_vol']).float().view(self.shape[2:])
        xx,yy,zz=[gpu(a).float() for a in self.axes]
        zz,yy,xx=torch.meshgrid(zz/self.cfg.hs,yy/(.5*self.cfg.ly),xx/(.5*self.cfg.lx),indexing='ij')
        dx,dy,dz=[gpu(np.convolve(np.diff(a),[.5,.5])).float() for a in self.axes]
        fraction=(v/(dz[:,None,None]*dy[None,:,None]*dx[None,None,:]).clamp_min(1.e-12)).clamp(0,1)
        j=torch.arange(8,device='cuda')
        bits=j[:,None]^j[None,:]
        N=torch.stack([torch.where(bits&b!=0,.25,.75) for b in [1,2,4]]).prod(0)
        y=((self.data[3].float()*self.data[4].float().clamp_min(1e-12).log10()).view(-1,8)@N).view(nz-1,ny-1,nx-1,8)
        logk=torch.zeros_like(v)
        for i in range(8):
            z,a,b=i//4,(i//2)%2,i%2
            logk[z:z+nz-1,a:a+ny-1,b:b+nx-1]+=y[:,:,:,i]
        logk=torch.where(gpu(base['active_node']).view_as(v),logk/v.clamp_min(1e-12),0.)
        pen=torch.zeros_like(v)
        pen.flatten().scatter_add_(0,self.conn.flatten(),(self.N32.square()*self.w32[:,None]).flatten())
        flag=(pen/self.diag[0,0]).tanh()
        pressure=self.diag[3,0].clamp_min(1.e-10).log10()
        scalars=[np.tanh(np.log10(max(base[k],1e-8))/3) for k in ('mp_num','me_num')]
        scalars.extend(self.case[k]/4 for k in ('kx','ky'))
        return torch.stack([(logk/1.8).tanh(),fraction,self.mask[0,0].float(),self.mask[3,0].float(),flag,
            xx,yy,zz,*[torch.full_like(v,float(a)) for a in scalars],((pressure-pressure.mean())/2.).tanh()])[None]

def load_nets():
    nets=source.load_models()
    nets['loop']=optimized(nets['loop'],'fast')
    return nets

def correction(g,c,kind,nets):
    net=nets[kind]
    if kind=='loop':
        gates=net.encode_material(g.static())
        def step(r):
            a=pack(r/g.diag)
            rms=a.square().mean().sqrt().clamp_min(1e-20)
            return unpack(rms*net.apply_vcycle(a/rms,gates),g.b)
        return step
    core=net.core if kind=='same' else net
    gate=core.material(c.static())
    T=core.basis(coords(g.cfg)).T.contiguous()
    if g.s!=1:
        move=strict.transfer(g,c)
        mass=move(g.mask.to(torch.complex64),True).real.clamp_min(1e-10)
    def step(r):
        dr=r/g.diag
        x=pack(dr if g.s==1 else move(dr,True)/mass)
        a=core.project(core.rhs(x)*(1+gate))
        y=(a.view(-1,64)@T).reshape(1,8,*g.shape[-3:])
        if kind=='same':y=y+net.jacobi_skip*pack(dr)
        return unpack(y,g.b)
    return step

PARAM={'loop':(.3,.25),'don':(.3,1/64),'same':(.4,.25),'jac':(.3,0.)}
BASE={'bottom':'loop','bottom_don':'don','bottom_same':'same',
      'bottom_j3':3,'bottom_j12':12,'bottom_j36':36,'bottom6':'loop'}
def make_pc(g,tag,nets):
    meta={'levels':[],'network_per_it':0,'fine_per_it':1}
    if tag in ('amg','gmg'):
        t=now()
        blocks=adapter._blocks(g)
        meta['assembly_s']=now()-t
        t=now()
        pc=mg.build(*adapter.mg_inputs(g),blocks,tag)
        meta['hierarchy_s']=now()-t
        meta['levels']=pc.levels
        ix=g.mask.flatten().nonzero().flatten()
        nu=5 if tag=='gmg' else 3
        def classic(r):
            a=pc(r.flatten()[ix],nu,.4,.6)
            z=torch.zeros_like(r,memory_format=torch.contiguous_format)
            z.view(-1).index_copy_(0,ix,a)
            return z
        return classic,meta
    if tag=='add':
        coarse=sc.coarse_map(g,g.b,nets['loop'],g.case,True)
        meta.update(levels=[g.s,1],network_per_it=1)
        return lambda r:r/g.diag+coarse(r),meta
    levels=[g]
    while levels[-1].s>1:levels.append(Grid(g.case,(levels[-1].s+1)//2))
    moves=[strict.transfer(a,b) for a,b in zip(levels,levels[1:])]
    meta['levels']=[a.s for a in levels]
    smooth=[]
    def smoother(m,kind):
        if isinstance(kind,int):
            def classic_bottom(r):
                x=.3*(r*m.jinv)
                for _ in range(kind-1):
                    x=x+.3*((r-m(x))*m.jinv)
                return x
            return classic_bottom
        w,alpha=PARAM[kind]
        if kind=='jac':
            def jj(r):
                x=w*(r*m.jinv)
                return x+w*((r-m(x))*m.jinv)
            return jj
        z=correction(m,levels[-1],kind,nets)
        def jnj(r):
            x=w*(r*m.jinv)
            if tag=='bottom6':
                for _ in range(5):x=x+w*((r-m(x))*m.jinv)
            x=x+alpha*z(r-m(x))
            if tag=='bottom6':
                for _ in range(5):x=x+w*((r-m(x))*m.jinv)
            return x+w*((r-m(x))*m.jinv)
        return jnj
    for i,m in enumerate(levels):
        kind=(BASE[tag] if m.s==1 else 'jac') if tag in BASE else tag
        smooth.append(smoother(m,kind))
        if kind in ('loop','don','same'):meta['network_per_it']+=1 if m.s==1 else 2
        if i==0:meta['fine_per_it']+=2*(1 if kind=='jac' else 2)+2
    def cycle(r,i=0):
        z=smooth[i](r)
        if i==len(moves):return z
        m,move=levels[i],moves[i]
        rc=move(r-m(z),True)
        z=z+move(cycle(rc,i+1),False)
        return z+smooth[i](r-m(z))
    return cycle,meta

def capture(g,pc):
    """Use the same graph capture and check policy for each family."""
    z=torch.randn_like(g.initial(),dtype=torch.complex64)*g.mask
    def op(v):
        x=pc(v*g.W)
        return x,g(x)/g.W
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):ref=op(z)
    torch.cuda.current_stream().wait_stream(stream)
    G=torch.cuda.CUDAGraph()
    with torch.cuda.graph(G,stream=stream):out=op(z)
    def replay(r):
        z.copy_(r)
        G.replay()
        return out
    x=torch.randn_like(z)*g.mask
    a=op(x)
    b=replay(x)
    err=[float((u-v).norm()/u.norm()) for u,v in zip(a,b)]
    assert max(err)<1.e-4 and torch.isfinite(b[0]).all(),err
    return replay,err

@torch.inference_mode()
def validate():
    nets=load_nets()
    c=case('2026121200')
    g=Grid(c,2)
    _,(m,b,x,*rest)=sc.build(2,c)
    pre=m.precompute_batch(b)
    orig=pre['static_feats']
    print('channel max',[(k,float((a-d).abs().max())) for k,(a,d) in enumerate(zip(orig[0],g.static()[0]))])
    print('initial',float((x-g.initial()).abs().max()),'reference',g.stats)
    assert (orig-g.static()).abs().max()<2e-5
    x=g.initial()+torch.randn_like(g.initial())*g.mask*.001
    check=cpu_check.check(g.cfg,g.axes,g.info,x[:,0].cpu().numpy(),threads=3)
    print('probe',check,g.residual(x)[1],flush=True)
    np.testing.assert_allclose([check['fp64_u'],check['fp64_q']],g.residual(x)[1],rtol=5e-11)
    for tag in ('jac','loop','don','same','bottom','add','gmg','amg'):
        p,meta=make_pc(g,tag,nets)
        fn,err=capture(g,p)
        print(tag,meta['network_per_it'],err,flush=True)
        del p,fn
if __name__=='__main__':validate()
