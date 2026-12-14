"""Real-valued time Biot systems and independent histories. Same geometry as run_phaseB_liquefaction."""
from pathlib import Path
import sys, math, json, time, dataclasses
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import torch
from scipy.interpolate import RegularGridInterpolator
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from realistic_3d.realistic_mpm_3d import RealisticTimeFlume3DConfig, StretchedMPMGeometry3D
from realistic_3d.realistic_time_mpm_3d import particle_kinematics_g2p_realistic_3d as kinematics
from ncs_validation.lowk.elastic_update import ElasticUpdate
@dataclass(frozen=True)
class LiqExpSpec:
    case_id: str
    lx: float
    ly: float
    hs: float
    water_depth: float
    period: float
    p0_pa: float
    kw: float
    k_soil: float
    G0: float
    nu: float
    storage: float
    gamma_w: float
    gamma_sub: float
    k0_lat: float           # 1.0 for vertical sigma'_v0 (Sassa), 0.41 for mean p' = gamma'*z*(1+2*K0)/3 (Sumer Eq. 1)
    sigma_floor: float
    has_pipe: bool
    pipe_radius: float
    xc: float
    zc: float
    c_rate: float
    csr_th: float
    c_half: float
    ru_max: float
    alpha_soft: float
    beta_fb: float          # Effective-stress CSR feedback factor (0.0 for Sumer, 0.80 for Sassa progressive LLF)
    q_gain: float           # Undrained elastoplastic tangent-softening source factor
    steps_per_wave: int
    n_waves: int
    ramp_waves: float = 1.0
    nx_node: int = 40
    ny_node: int = 12
    nz_node: int = 20
    alpha_x: float = 2.90
    alpha_z: float = 1.45

    @property
    def m_v(self) -> float:
        return (1.0 - 2.0 * self.nu) / (2.0 * self.G0 * (1.0 - self.nu))

    @property
    def sigma_factor(self) -> float:
        return (1.0 + 2.0 * self.k0_lat) / 3.0


def build_liq_geom_and_masks(spec: LiqExpSpec):
    tcfg = RealisticTimeFlume3DConfig(
        lx=spec.lx, ly=spec.ly, hs=spec.hs, water_depth=spec.water_depth,
        pipe_radius=spec.pipe_radius if spec.has_pipe else 0.001,
        nx_node=spec.nx_node, ny_node=spec.ny_node, nz_node=spec.nz_node,
        alpha_x=spec.alpha_x if spec.has_pipe else 0.01,
        alpha_z=spec.alpha_z,
        shear_modulus=spec.G0, poisson=spec.nu, gamma_w=spec.gamma_w,
        storage=spec.storage, gamma_sub=spec.gamma_sub, sigma_v0_min=spec.sigma_floor,
        steps_per_wave=spec.steps_per_wave,
        csr_rate=spec.c_rate, csr_half=spec.c_half,
        max_damage_ru=spec.ru_max, softening_alpha=spec.alpha_soft,
    )
    geom = StretchedMPMGeometry3D(tcfg)
    if spec.has_pipe:
        case = {
            "log10k": np.full((geom.nz_c, geom.ny_c, geom.nx_c), math.log10(spec.k_soil), dtype=np.float32),
            "period": spec.period, "water_depth": spec.water_depth, "wave_height": 0.1,
            "p0_pa": spec.p0_pa, "xc": spec.xc, "zc": spec.zc, "kw": spec.kw, "kx": spec.kw, "ky": 0.0,
        }
        info = geom.case_masks_and_params(case)
    else:
        vol_mp = geom.mp_vol_full.copy()
        kr_mp = np.ones(geom.n_mp, dtype=np.float64)
        nodal_vol = geom.nodal_vol_full.copy()
        active_node = np.ones(geom.n_nodes, dtype=bool)
        u_free = (~geom.is_bottom) & (~geom.is_side_x)
        v_free = (~geom.is_bottom) & (~geom.is_side_y)
        w_free = ~geom.is_bottom
        flu_free = ~geom.is_top
        pen_conn = np.zeros((1, 8), dtype=np.int64)
        pen_N = np.zeros((1, 8), dtype=np.float64)
        pen_w = np.zeros((1,), dtype=np.float64)
        info = {
            "vol_mp": vol_mp, "kr_mp": kr_mp, "mean_log10k": math.log10(spec.k_soil),
            "nodal_vol": nodal_vol, "active_node": active_node,
            "u_free": u_free, "v_free": v_free, "w_free": w_free, "flu_free": flu_free,
            "pen_conn": pen_conn, "pen_N": pen_N, "pen_w": pen_w,
        }
    return tcfg, geom, info



class Model:
    def __init__(self,case):
        self.case=case
        self.meta=json.loads((here/'time_inputs'/(case+'.json')).read_text())
        c=self.meta['spec']
        self.spec=s=LiqExpSpec(**{f.name:c[f.name] for f in dataclasses.fields(LiqExpSpec)})
        self.cfg,self.geom,self.data=cfg,g,d=build_liq_geom_and_masks(s)
        self.axes=(g.z_nodes_1d,g.y_nodes_1d,g.x_nodes_1d)
        self.shape=tuple(map(len,self.axes))
        self.dt=s.period/s.steps_per_wave
        self.cp=s.gamma_w*s.storage/(self.dt*s.k_soil)
        self.ce=s.gamma_w/(self.dt*s.k_soil*s.G0)
        self.mv=s.m_v*s.G0
        self.sig=np.maximum(s.gamma_sub*s.sigma_factor*(s.hs-g.mp_z),s.sigma_floor)
        self.active=d['vol_mp']>0
        self.mask=np.concatenate([d[k] for k in ['u_free','v_free','w_free','flu_free']])
        n=g.n_nodes
        self.uf=uf=self.mask[:3*n]
        self.qf=qf=self.mask[3*n:]
        self.nu=int(uf.sum())
        self.ndof=int(self.mask.sum())
        self.assemble()
        self.stages={}

    def assemble(self):
        g,d,act=self.geom,self.data,self.active
        uf,qf=self.uf,self.qf
        lam=self.cfg.lam_star
        n=g.n_nodes
        conn=g.conn[act]
        N=g.N[act]
        grad=[a[act] for a in (g.dN_dx,g.dN_dy,g.dN_dz)]
        w=d['vol_mp'][act,None,None]
        rows=np.repeat(conn[:,:,None],8,axis=2).ravel()
        cols=np.repeat(conn[:,None,:],8,axis=1).ravel()
        def op(a,b):
            return w*a[:,:,None]*b[:,None,:]
        def sparse(a):
            return sp.coo_matrix((a.ravel(),(rows,cols)),(n,n)).tocsr()
        gram=sum(op(a,a) for a in grad)
        self.M=sparse(op(N,N))
        self.K=sparse(d['kr_mp'][act,None,None]*gram)
        self.L=sp.vstack([sparse(-op(a,N)) for a in grad],format='csr')[uf]
        self.C=self.L[:,qf].tocsr()
        self.B=(-self.C.T).tocsr()
        self.Mf=self.M[qf][:,qf]
        p=d['pen_conn']
        pen=()
        if self.spec.has_pipe:
            pen=(np.repeat(p[:,:,None],8,2).ravel(),np.repeat(p[:,None,:],8,1).ravel(),
                 (d['pen_w'][:,None,None]*d['pen_N'][:,:,None]*d['pen_N'][:,None,:]).ravel())
        six=[]
        for i,a in enumerate(grad):
            for j,b in enumerate(grad[i:],i):
                six.append(gram+(lam+1)*op(a,a) if i==j else lam*op(a,b)+op(b,a))
        self.update=ElasticUpdate(n,uf,rows,cols,six,*pen)

    def stages_for(self,alpha):
        if alpha not in self.stages:
            F=self.K+(alpha*self.cp)*self.M
            self.stages[alpha]=(F,F[self.qf][:,self.qf].tocsr(),alpha*self.ce*self.B)
        return self.stages[alpha]

    def load(self,t):
        s,g=self.spec,self.geom
        ramp=.5*(1.-math.cos(math.pi*min(1.,t/(s.ramp_waves*s.period))))
        angle=t*2*math.pi/s.period
        q=np.zeros(g.n_nodes)
        q[g.is_top]=ramp*np.sin(angle-s.kw*g.node_xyz[g.is_top,0])
        traction=-ramp*np.sin(angle-s.kw*g.top_face_x)*g.top_face_w
        u=np.zeros(3*g.n_nodes)
        np.add.at(u[2*g.n_nodes:],g.top_face_nodes,traction[:,None]*g.top_face_N)
        return q,u[self.uf]-self.L@q

    def trajectory(self,solver,steps,tol,path):
        s,g,d=self.spec,self.geom,self.data
        x=np.zeros(self.ndof); last=x.copy()
        q=ev=qold=evold=damage=rate=np.zeros(g.n_mp)
        stiff=np.ones(g.n_mp)
        pts=np.asarray(self.meta['xyz'])[:,::-1]
        scale=s.p0_pa/(98.1 if s.has_pipe else 1000)
        probes=[np.zeros(len(pts))]
        metrics=[]
        start=time.monotonic()
        for k in range(steps):
            t=(k+1)*self.dt
            a=1.5 if k else 1.
            F,Q,B=self.stages_for(a)
            lift,bu=self.load(t)
            history=(self.cp*(2*q-.5*qold)+self.ce*(2*ev-.5*evold)) if k else self.cp*q+self.ce*ev
            init=2*x-last if k else x.copy()
            g_use=stiff; r_use=rate
            for pic in range(2):
                src=self.ce*s.q_gain*(self.mv/g_use)*(self.sig/s.p0_pa)*(r_use*self.dt)
                pressure=d['vol_mp']*(history+src)
                bq=np.bincount(g.conn.ravel(),(pressure[:,None]*g.N).ravel(),minlength=g.n_nodes)
                rhs=np.r_[bu,(bq-F@lift)[self.qf]]
                U=self.update(g_use[self.active])
                A=sp.bmat([[U,self.C],[B,Q]],format='csr')
                A.sort_indices()
                norms=np.array([np.linalg.norm(bu),np.linalg.norm(rhs[self.nu:])]).clip(1.e-20)
                W=np.repeat(norms,[self.nu,self.ndof-self.nu])
                clock=time.monotonic()
                init,m=solver.solve(A,U,B,Q,g_use,a,rhs,W,init,tol)
                duration=time.monotonic()-clock
                err=(rhs-A@init)/W
                eu=float(np.linalg.norm(err[:self.nu])); ep=float(np.linalg.norm(err[self.nu:]))
                if not np.isfinite([eu,ep]).all() or max(eu,ep)>tol*(1+1e-8):
                    raise ArithmeticError((k+1,pic+1,eu,ep,m))
                metrics.append(dict(step=k+1,pic=pic+1,eu=eu,eq=ep,seconds=duration,**m))
                y=np.zeros(4*g.n_nodes)
                y[-g.n_nodes:]=lift
                y[self.mask]=init
                state=y.reshape((4,*self.shape))
                qn,en,tau=kinematics(g,*state,g_use)
                eff=np.maximum(self.sig-s.beta_fb*np.maximum(s.p0_pa*qn,0.),.18*self.sig)
                excess=np.maximum(s.p0_pa*tau/eff-s.csr_th,0.)**2
                rr=np.where(self.active,(s.c_rate/s.period)*excess/(s.c_half+excess)*np.maximum(s.ru_max-damage,0.),0.)
                next_damage=np.clip(damage+.5*(rate+rr)*self.dt,0.,s.ru_max)
                g_use=1.-s.alpha_soft*next_damage; r_use=rr
            qold,evold,q,ev=q,ev,qn,en
            last,x=x,init
            stiff,damage,rate=g_use,next_damage,rr
            probes.append(scale*RegularGridInterpolator(self.axes,state[3])(pts))
            if k==0 or (k+1)%16==0 or k+1==steps:
                print(self.case,solver.label,k+1,'iters',sum(r['iterations'] for r in metrics),'seconds',round(time.monotonic()-start,3),'probes',probes[-1],flush=True)
        data=dict(method=solver.label,case=self.case,steps=steps,dof=self.ndof,elapsed_s=time.monotonic()-start,
            nsolves=len(metrics),tol=tol,max_residual=max(max(r['eu'],r['eq']) for r in metrics),
            iterations=sum(r['iterations'] for r in metrics),metrics=metrics,
            t=(np.arange(steps+1)*self.dt).tolist(),probes=np.asarray(probes).tolist(),details=solver.info())
        path.write_text(json.dumps(data,allow_nan=False),encoding='utf8')
        return data

