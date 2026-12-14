"""Stress inputs. All variants use the same original pressure column as x0."""
from pathlib import Path
import sys,os
from dataclasses import dataclass,asdict
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'ncs_lbr')]
import mesh
@dataclass(frozen=True)
class Config(mesh.RealisticFlume3DConfig):
    az:float=1.0

PROFILES={
    'base':{},'k6':dict(span=6.),'k10':dict(span=10.),
    'g10':dict(coupling=10.),'g100':dict(coupling=100.),
    'v49':dict(nu=.49),'v499':dict(nu=.499),
    'az2':dict(az=.01),'az4':dict(az=.0001)}
EXTREME=['k10','g100','v499','az4']
PILOT=[4,16]
VERIFY=[5,17,6,18]
def case(i,mode):
    with np.load(ROOT/f'ncs_validation/holdout/raw/{2026121200+i}.npz') as f:
        return dict(log10k=f['field'],log10k_grid=tuple(f[t] for t in ('x','y','z','field')),
                    **{k:f[k].item() for k in f.files if f[k].ndim==0},stress=mode,index=i)
def build(c,s):
    cfg0,axes,info=mesh.build_mesh(c,s)
    p=PROFILES[c['stress']]
    opt=asdict(cfg0)
    opt.update(poisson=p.get('nu',cfg0.poisson),az=p.get('az',1.),
               shear_modulus=cfg0.shear_modulus/p.get('coupling',1.))
    cfg=Config(**opt)
    if 'span' in p:
        # Stretch log k about each mesh's volume mean. The source grid map
        # fixes the exponent for all discretizations of this material.
        factor=p['span']/np.ptp(c['log10k'].astype(np.float64))
        info['kr_mp']=np.power(info['kr_mp'],factor)
    if 'nu' in p:
        info['pen_w']=info['pen_w']*((cfg.lam_star+2)/(cfg0.lam_star+2))
    info['me_num']*=p.get('coupling',1.)
    return cfg,axes,info

def meta(cfg,a):
    k=a['kr_mp'][a['vol_mp']>0]
    ratio=a['me_num']/a['mp_num']/(cfg.lam_star+2)
    return dict(lam_star=cfg.lam_star,nu=cfg.poisson,G=cfg.shear_modulus,az=cfg.az,
                contrast=float(k.max()/k.min()),k_ref=10**a['mean_log10k'],mp=a['mp_num'],
                me=a['me_num'],coupling_ratio=ratio)
if __name__=='__main__':
    out=HERE/'inputs'
    out.mkdir(exist_ok=True)
    for i in PILOT:
        for mode in ['base',*EXTREME]:
            cfg,axes,info=build(case(i,mode),1)
            np.savez_compressed(out/f's1_{i:02d}_{mode}.npz',**info,lam_star=cfg.lam_star,az=cfg.az)
            print(i,mode,meta(cfg,info))
