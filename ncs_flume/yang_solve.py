"""Yang 45 no-pipe Biot box tests. Two GPUs per system, both methods.

Reuse the previous ncs_dual calculation, substituting the measured sand-box
parameters, no-pipe geometry and wave inputs. Observation data never enter
the discrete model or the solver. The original Arnoldi+LBR algorithm runs
on two equal slabs. For Schur-SA-AMG the MG cycles use GPU 0 and the full
Arnoldi basis plus reorthogonalization use GPU 1.
"""
from pathlib import Path
from unittest.mock import patch
import argparse
import hashlib
import json
import os
import sys
import time

from yang_score import score, write, OBS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'ncs_dual'),str(ROOT/'ncs_amg'),str(ROOT/'ncs_round2/yang'),str(ROOT)]
# The original Yang direct solver is CPU-only. Keep the caller's GPU allocation.
with patch.dict(os.environ, {}):
    import model as yg
import numpy as np
import torch
from parallel import Distributed, Slabs, solve, st, now
import slabs
import operator_h8
from compare import Schur


class DualSchur:
    """Use the existing Schur cycle and Arnoldi routine on separate devices."""
    def __init__(self, base):
        self.base=base
        self.g=base.g

    def step(self,v):
        assert v.device.index==1
        dz,w=self.base.step(v.to(0,non_blocking=True))
        return dz.to(1,non_blocking=True),w.to(1,non_blocking=True)

    def run(self,cap,restart,tol):
        g=self.g
        g.count=[0,0]
        t=now()
        x=g.initial()
        h,e=g.residual(x)
        V=torch.empty((restart+1,h.numel()),device='cuda:1',dtype=h.dtype)
        Z=torch.empty_like(V[1:])
        step=0
        history=[[0,*e]]
        while step<cap and max(e)>tol:
            m=min(cap-step,restart)
            k,_,y=st.arnoldi(h.to(1),V[:m+1],Z[:m],self,tol)
            step+=k
            x.add_(st.combine(Z[:k],y,h))
            h,e=g.residual(x)
            history.append([step,*e])
        return x,dict(steps=step,u=e[0],q=e[1],solve_s=now()-t,passed=max(e)<=tol,
                      history=history,calls=g.count,arnoldi_device=V.device.index)


def ref_field(plane, k, ny):
    nx=plane.shape[2]
    nz=plane.shape[1]
    field=np.zeros((4,nz,ny,nx),np.complex128)
    field[[0,2,3]]=plane[:,:,:,k][:,:,None,:]
    return field


def audit(g,field,tol):
    check=st.check(g.cfg,g.axes,g.info,field,threads=3)
    if max(check['fp64_u'],check['fp64_q'])>tol or check['fixed_max']!=0:
        raise ArithmeticError(check)
    return check


def relative(x,y):
    def rel(i):
        return float(np.linalg.norm(x[i]-y[i])/np.linalg.norm(y[i]))
    return rel(slice(3)),rel(3)


def run_pair(net,geo,coarse,i,j,previous,opts):
    test=1+5*i+j
    phase=yg.case(geo,i,j)
    nx,ny,nz=geo.nx_n,geo.ny_n,geo.nz_n
    t=now()
    info=geo.case_masks_and_params(phase)
    assert np.array_equal(info['vol_mp'],geo.mp_vol_full) and len(info['pen_w'])==0
    axes=(geo.x_nodes_1d,geo.y_nodes_1d,geo.z_nodes_1d)
    # Only replace the input builder, so both methods consume identical data.
    def mesh(case,scale):
        return geo.cfg,axes,info
    with patch.object(slabs,'build_mesh',mesh):
        g=Slabs(phase,1,False)
    with patch.object(operator_h8,'build_mesh',mesh):
        a=st.Grid(phase,1,False)
    assert a.stats['dof']==g.stats['dof']
    np.testing.assert_allclose([g.stats['bu'],g.stats['bq']],[a.stats['bu'],a.stats['bq']],rtol=1e-11)
    mesh_s=now()-t
    t=now()
    # The coarse training mesh is 40x12x20, resampled over the same Yang box.
    with patch.object(st.ex.sc,'StretchedMPMGeometry3D',lambda _:coarse):
        pc=Distributed(net,g,yg.case(coarse,i,j))
    setup_lbr=now()-t
    # K and the fixed-stress hierarchy depend on T and the material but not L.
    # The five different waves are five separate right-hand-side solves.
    t=now()
    if previous is None:
        previous=Schur(a)
        check_s=previous.verify_s
    else:
        for key in ('mp_num','me_num'):
            assert previous.g.info[key]==info[key]
        for key in ('kr_mp','vol_mp',*st.ex.sc.FREE):
            assert np.array_equal(info[key],previous.g.info[key])
        previous.g=a
        previous.levels=[a]
        check_s=0.
    mg=DualSchur(previous)
    setup_amg=now()-t-check_s
    if test==1:
        solve(pc,4,4,opts.tol)
        mg.run(4,4,opts.tol)
    z,lbr=solve(pc,opts.cap,opts.restart,opts.tol)
    field=np.concatenate([v[:,0].cpu().numpy() for v in z],axis=1)
    v,amg=mg.run(opts.cap,opts.restart,opts.tol)
    amg_field=v[:,0].cpu().numpy()
    if not lbr['passed'] or not amg['passed']:
        raise ArithmeticError((test,lbr['u'],lbr['q'],amg['u'],amg['q']))
    np.testing.assert_allclose(lbr['history'][0],amg['history'][0],rtol=1e-11)
    assert sum(lbr['owned_dof'])==a.stats['dof'] and min(map(min,lbr['h8_calls_per_gpu']))>0
    assert lbr['attempts']>0
    qa=audit(g,field,opts.tol)
    qb=audit(a,amg_field,opts.tol)
    return previous,field,amg_field,dict(test=test,T_s=float(yg.PERIOD[i]),U_m_s=float(yg.U[j]),
            L_m=float(yg.L[i,j]),nx=nx,ny=ny,nz=nz,dof=g.stats['dof'],particles=geo.n_mp,
            dof_gpu0=lbr['owned_dof'][0],dof_gpu1=lbr['owned_dof'][1],
            mesh_s_both=mesh_s,lbr_setup_s=setup_lbr,amg_setup_s=setup_amg,
            new_amg_hierarchy=int(j==0),amg_probe_error=previous.stats['probe_error'],
            lbr_steps=lbr['steps'],amg_steps=amg['steps'],lbr_s=lbr['solve_s'],amg_s=amg['solve_s'],
            start_epoch=lbr['start_epoch'],end_epoch=lbr['end_epoch'],
            LBR_attempts=lbr['attempts'],LBR_accepted=lbr['accepted'],
            lbr_gpu0_fp32=lbr['h8_calls_per_gpu'][0][0],lbr_gpu0_fp64=lbr['h8_calls_per_gpu'][0][1],
            lbr_gpu1_fp32=lbr['h8_calls_per_gpu'][1][0],lbr_gpu1_fp64=lbr['h8_calls_per_gpu'][1][1],
            amg_gpu0_fp32=amg['calls'][0],amg_gpu0_fp64=amg['calls'][1],amg_basis_gpu=amg['arnoldi_device'],
            lbr_cpu_u=qa['fp64_u'],lbr_cpu_q=qa['fp64_q'],amg_cpu_u=qb['fp64_u'],amg_cpu_q=qb['fp64_q'],
            lbr_fixed_max=qa['fixed_max'],amg_fixed_max=qb['fixed_max']),g


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--shape',type=int,nargs=3,default=[40,12,20],metavar=('NX','NY','NZ'))
    p.add_argument('--cap',type=int,default=4000)
    p.add_argument('--restart',type=int,default=16)
    p.add_argument('--tol',type=float,default=1e-8)
    p.add_argument('--comsol',type=Path)
    opts=p.parse_args()
    dest=opts.out
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'runs.csv').exists():raise FileExistsError('use a fresh output directory')
    assert torch.cuda.device_count()==2
    nx,ny,nz=opts.shape
    assert nz%2==0 and min(opts.shape)>=4
    torch.set_num_threads(1)
    torch.manual_seed(20261212)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    st.kernel()
    net=st.ex.configure()
    h=hashlib.sha256(st.ex.CP.read_bytes()).hexdigest()
    geo=yg.geometry(nx,nz,ny)
    coarse=yg.geometry(40,20,12)
    exact=yg.Section(nx,nz)
    env=dict(torch=torch.__version__,cuda=torch.version.cuda,
             gpus=[torch.cuda.get_device_name(i) for i in range(2)],
             checkpoint_sha256=h,grid=opts.shape,restart=opts.restart,tol=opts.tol,
             cap=opts.cap,frequency_matrices=9,loads=45,
             case='Yang first 45 tests',geometry=vars(geo.cfg))
    st.save(dest/'environment.json',env)
    print('Yang',env,flush=True)
    transfers=[]
    runs=[]
    for i,t in enumerate(yg.PERIOD):
        matrix=None
        plane,_=exact.solve(i)
        for j,u in enumerate(yg.U):
            k=5*i+j+1
            print('Yang start',k,t,u,flush=True)
            matrix,x,y,row,g=run_pair(net,geo,coarse,i,j,matrix,opts)
            ref=ref_field(plane,j,ny)
            qc=audit(g,ref,opts.tol)
            row['lu_cpu_u'],row['lu_cpu_q']=qc['fp64_u'],qc['fp64_q']
            row['lbr_vs_lu_u'],row['lbr_vs_lu_q']=relative(x,ref)
            row['amg_vs_lu_u'],row['amg_vs_lu_q']=relative(y,ref)
            row['lbr_vs_amg_u'],row['lbr_vs_amg_q']=relative(x,y)
            runs.append(row)
            H={label:yg.sense(geo,val[3]) for label,val in [('LBR',x),('AMG',y),('LU',ref)]}
            for m,d in enumerate(yg.DEPTH):
                v=dict(test=k,T_s=t,U_m_s=u,L_m=yg.L[i,j],depth_cm=round(100*d))
                for label,a in H.items():
                    v[label+'_re'],v[label+'_im']=a[m].real,a[m].imag
                transfers.append(v)
            write(dest/'runs.csv',runs)
            write(dest/'transfer.csv',transfers)
            print('Yang done',k,row['lbr_steps'],row['amg_steps'],row['LBR_accepted'],
                  row['lbr_vs_lu_q'],row['amg_vs_lu_q'],flush=True)
    if OBS.is_file():
        score(dest,opts.comsol)
    else:
        print('Optional Yang observations absent. Run yang_score.py after extracting the signals.')
    print('FINISHED Yang',len(runs),len(transfers),flush=True)

if __name__=='__main__':
    main()

