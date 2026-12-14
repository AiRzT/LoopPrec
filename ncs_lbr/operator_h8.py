"""On-the-fly H8 operator. The fine mesh, residual and boundary lift stay FP64."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch
from mesh import build_mesh, check_mesh
from cpu_check import check
from realistic_3d.realistic_mpm_3d import StretchedMPMGeometry3D
from types import SimpleNamespace

@lru_cache(None)
def kernel():
    arch = ''.join(map(str,torch.cuda.get_device_capability()))
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'h8.so'
        subprocess.run(['nvcc','-arch=sm_'+arch,'-O3','--shared','-Xcompiler','-fPIC',
                        str(Path(__file__).with_name('h8.cu')),'-o',str(so)],check=True)
        fn=ct.CDLL(str(so)).apply_h8
        fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*5+[ct.c_double]*3+[ct.c_void_p]*3
        fn.restype=ct.c_int
        return fn


def gpu(x):
    return torch.as_tensor(x,device='cuda')


def refined_surface(case,cfg,axes,info,s):
    # Preserve the original penalty law. Increase only the quadrature density.
    x,y,z=axes
    dx,dy,dz=map(np.diff,axes)
    nx,ny,nz=map(len,axes)
    geo=SimpleNamespace(cfg=cfg,nx_n=nx,ny_n=ny,nz_n=nz,nx_c=nx-1,ny_c=ny-1,nz_c=nz-1,
        x_nodes_1d=x,y_nodes_1d=y,z_nodes_1d=z,dx_c=dx,dy_c=dy,dz_c=dz,
        h_pipe_min=float(min(dx.min(),dz.min())))
    info['pen_conn'],info['pen_N'],info['pen_w']=StretchedMPMGeometry3D.build_pipe_surface_penalty(
        geo,case['xc'],case['zc'],max(96,48*s),max(32,24*s))


class Grid:
    def __init__(self,case,s,refine=True,keep=True):
        self.s=s
        cfg,axes,info=build_mesh(case,s)
        if refine:
            refined_surface(case,cfg,axes,info,s)
        self.cfg,self.axes=cfg,axes
        self.info=info if keep else None
        self.xyz=tuple(map(len,axes))
        self.shape=(4,1,*self.xyz[::-1])
        self.data=[gpu(1./np.diff(x)) for x in axes]+[gpu(info[k]) for k in ('vol_mp','kr_mp')]
        self.args=(*self.xyz,*(x.data_ptr() for x in self.data),cfg.lam_star,info['mp_num'],info['me_num'])
        self.mask=gpu(np.stack([info[k] for k in ('u_free','v_free','w_free','flu_free')])).view(self.shape)
        self.ce=gpu(np.array([info['me_num']],np.float32))
        self.conn,self.N,self.w=(gpu(info[k]) for k in ('pen_conn','pen_N','pen_w'))
        self.N32=self.N.float()
        self.w32=self.w.float()
        self.fw=gpu(info['fw_top'].reshape(self.shape[-3:])[-1])
        self.count=[0,0]
        d=torch.zeros(5,int(np.prod(self.xyz)),dtype=torch.float32,device='cuda')
        self.launch(2,d,d)
        add=torch.zeros_like(d[0])
        add.scatter_add_(0,self.conn.flatten(),(self.N32.square()*self.w32[:,None]).flatten())
        d[:3]+=add
        d[3].hypot_(d[4])
        self.diag=d[:4].view(self.shape).clamp_min_(1.e-12).masked_fill_(~self.mask,1.)
        if keep:
            lift=torch.zeros(self.shape,device='cuda',dtype=torch.complex128)
            lift[3,0,-1]=gpu(info['q_dirichlet'].reshape(self.shape[-3:])[-1])
            b=self.raw_residual(lift)
            bu,bq=b[:3].norm(),b[3].norm()
            self.W64=torch.stack((bu,bu,bu,bq)).view(4,1,1,1,1)
            self.W=self.W64.float()
            self.stats=dict(scale=s,shape=self.xyz,dof=int(self.mask.sum()),particles=self.data[-1].numel(),
                            penalty=len(self.w),bu=float(bu),bq=float(bq))
            del b,lift

    def launch(self,mode,x,y):
        code=kernel()(mode,*self.args,x.data_ptr(),y.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError(f'CUDA launch {code}')

    def __call__(self,x):
        assert x.shape==self.shape and x.dtype in (torch.complex64,torch.complex128) and x.is_cuda
        x=x.resolve_conj().contiguous()
        double=x.dtype==torch.complex128
        y=torch.zeros_like(x)
        self.launch(int(double),x,y)
        self.count[int(double)]+=1
        N,w=(self.N,self.w) if double else (self.N32,self.w32)
        p=(x[:3].view(3,-1)[:,self.conn]*N).sum(-1)*w
        y[:3].view(3,-1).scatter_add_(1,self.conn.flatten().expand(3,-1),(p.unsqueeze(-1)*N).flatten(1))
        return y.mul_(self.mask)

    def initial(self):
        x=torch.zeros(self.shape,dtype=torch.complex128,device='cuda')
        x[3,0]=gpu(self.info['q_col'].reshape(self.shape[-3:]))
        return x

    def raw_residual(self,x):
        assert x.dtype==torch.complex128
        r=self(x).neg_()
        r[2,0,-1]+=self.fw*self.mask[2,0,-1]
        return r

    def residual(self,x):
        r=self.raw_residual(x).div_(self.W64)
        norms=[float(r[:3].norm()),float(r[3].norm())]
        if not np.isfinite(norms).all():
            raise FloatingPointError(norms)
        return r.to(torch.complex64),norms


def validate(case,sc):
    from double_check import _product
    data=check_mesh(case)
    grid=Grid(case,2,False)
    geom=sc.StretchedMPMGeometry3D(grid.cfg)
    info=geom.case_masks_and_params(case)
    stats,system=sc.build(2,case)
    m,b,x0,*_=system
    pre=m.precompute_batch(b)
    ref=torch.stack([pre[k] for k in ('du','dv','dw','dp')])
    data['diag']=float(((grid.diag-ref)/ref).abs().max())
    assert data['diag']<1e-5,data
    for block in range(3):
        x=torch.randn_like(x0,dtype=torch.complex128)*grid.mask
        if block==0:x[3]=0
        if block==1:x[:3]=0
        cpu=_product(geom,info,x.cpu().numpy().reshape(4,-1))
        target=gpu(cpu).reshape_as(x)*grid.mask
        for bits,dtype,lim in [(64,torch.complex128,1e-12),(32,torch.complex64,1.e-5)]:
            out=grid(x.to(dtype))
            errors=[float((a-z).norm()/z.norm()) for a,z in zip(out,target)]
            data[f'block{block}_{bits}']=errors
            assert max(errors)<lim,errors
    x=grid.initial()
    x+=torch.randn_like(x)*grid.mask*.001
    cpu=check(grid.cfg,grid.axes,grid.info,x[:,0].cpu().numpy())
    _,gpu_errors=grid.residual(x)
    data['cpu']=cpu
    data['gpu']=gpu_errors
    np.testing.assert_allclose([cpu['fp64_u'],cpu['fp64_q']],gpu_errors,rtol=3e-12)
    return data

