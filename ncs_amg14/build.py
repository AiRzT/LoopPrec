"""Assemble individual fine CSR blocks, retain only smoothed transfers and Galerkin blocks."""
import sys, os, gc, time, json, resource, argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import pyamg
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'ncs_lbr'),str(ROOT/'ncs_amg')]
import strict as st
import operator_h8 as op
import fine

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20

def save(path,mat):
    a=sp.csr_matrix(mat,copy=False)
    a.sum_duplicates()
    a.sort_indices()
    sp.save_npz(path,a,compressed=False)

def read(path):
    return sp.load_npz(path)

def build_grid(s,seed):
    case=st.ex.bench.sample(seed)[0]
    cfg,axes,info=op.build_mesh(case,s)
    op.refined_surface(case,cfg,axes,info,s)
    return SimpleNamespace(cfg=cfg,axes=axes,info=info,xyz=tuple(map(len,axes)),s=s)

def task(key):
    i,j=map(int,key)
    t=time.perf_counter()
    info=dict(block=key)
    print(time.strftime('%T'),key,'building',flush=True)
    A=fine.component(g,i,j,real_sum=(i==3))
    info.update(nnz=int(A.nnz),assembly=time.perf_counter()-t)
    print(time.strftime('%T'),key,'nnz',A.nnz,'RSS',round(rss(),2),flush=True)
    if i==j:
        np.random.seed(3407)
        # Diagonal is the positive scaling D for H=Re(S)+Im(S) or K_ii.
        np.save(d/f'd{i}.npy',A.diagonal())
        A.eliminate_zeros()
        ml=pyamg.smoothed_aggregation_solver(A,symmetry='symmetric',
            strength=('symmetric',{'theta':.02}),aggregate='standard',
            smooth=('jacobi',{'weighting':'local','omega':1.15}),
            improve_candidates=None,presmoother=None,postsmoother=None,
            max_coarse=384 if i==3 else 128,max_levels=12)
        levels=[]
        for k,level in enumerate(ml.levels[:-1]):
            save(d/f'P{i}_{k}.npz',level.P)
            levels.append([*level.P.shape,int(level.P.nnz)])
        info['prolongations']=levels
        if i<3:
            # Same symmetric Galerkin block produced by PyAMG's scalar setup.
            B=ml.levels[1].A
            del A,ml
        else:
            del A,ml
            gc.collect()
            A=fine.component(g,3,3)
            P=read(d/'P3_0.npz')
            B=P.T.tocsr()@(A@P)
            del A,P
    else:
        P=read(d/f'P{j}_0.npz')
        AP=A@P
        del A,P
        B=read(d/f'P{i}_0.npz').T.tocsr()@AP
        del AP
    save(d/f'C{key}.npz',B)
    info.update(coarse_nnz=int(B.nnz),seconds=time.perf_counter()-t,peak_GiB=rss())
    st.save(d/f'done{key}.json',info)
    print(time.strftime('%T'),key,'done',info,flush=True)

def verify(g):
    from adapter import _blocks
    ref=_blocks(g)
    sizes=[int(g.info[k].sum()) for k in st.ex.sc.FREE]
    offsets=np.cumsum([0,*sizes])
    errs={}
    for key in ['00','11','22','01','02','12','33','33H']:
        i,j=map(int,key[:2])
        m=fine.component(g,i,j,real_sum=len(key)>2)
        a=ref[2] if i==3 else ref[0][offsets[i]:offsets[i+1],offsets[j]:offsets[j+1]]
        if len(key)>2:a=a.real+a.imag
        diff=m-a
        errs[key]=float(sp.linalg.norm(diff)/sp.linalg.norm(a))
    print('CSR checks',errs,flush=True)
    assert max(errs.values())<1e-12
    return errs

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scale',type=int)
    p.add_argument('--seed',type=int,default=-1)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--check',action='store_true')
    opt=p.parse_args()
    if opt.check and opt.scale>2: raise ValueError('reference mesh too large')
    d=Path('cache')/f's{opt.scale}_{opt.seed}'
    d.mkdir(parents=True,exist_ok=True)
    print('mesh',opt.scale,opt.seed,flush=True)
    fine._kernel()
    t=time.perf_counter()
    g=build_grid(opt.scale,opt.seed)
    mesh_s=time.perf_counter()-t
    dof=sum(int(g.info[k].sum()) for k in st.ex.sc.FREE)
    print('free DOF',dof,'mesh',mesh_s,'s',flush=True)
    if opt.scale==14 and opt.seed==-1: assert dof==103050746
    checks=verify(g) if opt.check else None
    t=time.perf_counter()
    keys=['00','11','22','33','01','02','12']
    pending=[k for k in keys if not (d/f'done{k}.json').exists()]
    if opt.workers==1:
        for k in pending:task(k)
    else:
        # Fork a pristine CPU-only process for each block. Share immutable mesh arrays.
        # Never fork after invoking OpenMP or CUDA.
        if opt.check: raise ValueError('choose one worker for a reference check')
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=opt.workers,mp_context=mp.get_context('fork')) as pool:
            list(pool.map(task,pending))
    setup_s=time.perf_counter()-t
    parts=[json.loads((d/f'done{k}.json').read_text()) for k in keys]
    out=dict(dof=dof,scale=opt.scale,seed=opt.seed,mesh_s=mesh_s,setup_s=setup_s,
             parts=parts,workers=opt.workers,rebuilt=pending,checks=checks)
    st.save(d/'built.json',out)
    print('READY',d,dof,mesh_s,setup_s,flush=True)

