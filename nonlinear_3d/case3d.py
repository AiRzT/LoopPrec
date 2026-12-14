"""Common physical problem. Generate a single soil field independently of the solve grid."""
from pathlib import Path
from types import SimpleNamespace
import json,sys,math
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'ncs_flume')]
from time_system import Model
from realistic_3d.realistic_mpm_3d import (StretchedMPMGeometry3D,RealisticTimeFlume3DConfig,
    generate_realistic_trench_case_3d,load_comsol_grid_log10k)
from realistic_3d.realistic_time_mpm_3d import mudline_wave_time_realistic_3d
native=here/'native'
def generate():
    c=RealisticTimeFlume3DConfig()
    g=StretchedMPMGeometry3D(c)
    grid=g.x_cells_1d,g.y_cells_1d,g.z_cells_1d
    b=generate_realistic_trench_case_3d(np.random.default_rng(20261214),c,*grid,allow_uniform=False)
    b['beta_deg']=32.
    b['kx']=b['kw']*math.cos(math.radians(b['beta_deg']))
    b['ky']=b['kw']*math.sin(math.radians(b['beta_deg']))
    h=b.pop('log10k')
    native.mkdir(exist_ok=True)
    with (native/'soil.txt').open('w',encoding='ascii') as f:
        f.write('% Grid\n')
        for a in grid:np.savetxt(f,a[None],fmt='%.17g')
        f.write('% Data\n')
        np.savetxt(f,h.reshape(-1,len(grid[0])),fmt='%.17g')
    (native/'params.json').write_text(json.dumps(b,indent=2))
    pts=[[b['xc'],0.,b['zc']-.11],[b['xc']+.13,.3,.49],[b['xc']-.13,-.3,.49]]
    pts+=[[x,y,z] for x in [-1.,-.5,-.16,.16,.5,1.] for y in [-.4,0,.4] for z in [.14,.34,.47,.535]]
    np.savetxt(native/'points.xyz',pts,fmt='%.17g')
    print(b,len(pts))
class Problem(Model):
    def __init__(self,nx=32,ny=8,nz=16,spw=16):
        p=json.loads((native/'params.json').read_text())
        self.spec=s=SimpleNamespace(**p)
        self.cfg=c=RealisticTimeFlume3DConfig(nx_node=nx,ny_node=ny,nz_node=nz,water_depth=s.water_depth,steps_per_wave=spw)
        self.geom=g=StretchedMPMGeometry3D(c)
        self.data=d=g.case_masks_and_params(dict(**p,log10k_grid=load_comsol_grid_log10k(str(native/'soil.txt'))))
        self.axes=(g.z_nodes_1d,g.y_nodes_1d,g.x_nodes_1d)
        self.shape=tuple(map(len,self.axes))
        self.dt=s.period/spw
        self.kref=10.**d['mean_log10k']
        self.cp=c.gamma_w*c.storage/(self.dt*self.kref)
        self.ce=c.gamma_w/(self.dt*self.kref*c.shear_modulus)
        self.mv=1./(c.lam_star+2.)
        self.sig=np.maximum(c.gamma_sub*(c.hs-g.mp_z),c.sigma_v0_min)
        self.active=d['vol_mp']>0
        self.mask=np.concatenate([d[k] for k in ['u_free','v_free','w_free','flu_free']])
        self.uf=self.mask[:3*g.n_nodes]
        self.qf=self.mask[3*g.n_nodes:]
        self.nu=int(self.uf.sum())
        self.ndof=int(self.mask.sum())
        self.assemble()
        self.stages={}
def load(s,k):
    g=s.geom
    a=s.spec
    t=k*s.dt
    b=t/a.period
    env=.82+.24*np.sin(2*np.pi*b/16)+.12*np.sin(2*np.pi*b/7)
    fw,lift=mudline_wave_time_realistic_3d(g,a.kx,a.ky,2*np.pi/a.period,a.period,t)
    u=np.zeros(3*g.n_nodes)
    u[2*g.n_nodes:]=fw
    return env*lift,env*(u[s.uf]-s.L@lift),float(env*.5*(1.-np.cos(np.pi*min(1.,b))))
if __name__=='__main__': generate()
