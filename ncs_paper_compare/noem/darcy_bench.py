"""CPU replay of NOEM Darcy demos + exact-Dirichlet Q4 companion systems.
Run: python -B darcy_bench.py [linear flip ellipse nonlinear]
Source unchanged in upstream/. Timing excludes weights I/O, common coordinates,
one Hessian warm-up, error scoring, writing, and all figures. No retraining.
"""
from __future__ import annotations
import os, sys, io, time, json, hashlib, csv, warnings, contextlib
from pathlib import Path
os.environ['MPLBACKEND']='Agg'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.interpolate import griddata
import torch
torch.set_num_threads(1)
here=Path(__file__).resolve().parent
up=here/'upstream'
source=up/'darcy_flow'
dest=here/'darcy_outputs'
sys.path.insert(0,str(up))
from src.util.fcnn import BaseNetwork
from src.util.mideeponet import MIDeepONet
from src.util.deeponet import DeepONet
from darcy_flow.linear_permeability import main as lin
from darcy_flow.nonlinear_permeability import main as nonlin
from darcy_flow.fem_solver.element import don_element as ldon
from darcy_flow.fem_solver_nonlinear_darcy.element import don_element_nonlinear_darcy as ndon
from darcy_flow.fem_solver.element import quaelement as lqua
from darcy_flow.fem_solver_nonlinear_darcy.element import quaelement as nqua
warnings.filterwarnings('ignore',message='To copy construct from a tensor.*')

clock=time.perf_counter
xy=np.asarray(lin.fem_solver.get_node(2.,2.,40,40))
ele=np.asarray(lin.fem_solver.get_mesh(40,40))
bc=np.r_[0:1681:41,40:1681:41]
free=np.setdiff1d(np.arange(len(xy)),bc)
core=np.flatnonzero((np.abs(xy-1.)<.5).all(axis=1))
mask=np.isin(free,core)
inter=np.array(lin.get_oneBC_nodeid(40,40))
qidx=np.r_[0:41,1640:1681]
cen=xy[ele].mean(axis=1)
central=(abs(cen-1.)<.5).all(axis=1)
keep=np.setdiff1d(np.arange(len(xy)),core)
to_small=np.full(len(xy),-1)
to_small[keep]=np.arange(len(keep))
mesh=to_small[ele[~central]]
assert mesh.min()>=0 and len(mesh)==1200 and len(free)==1599 and len(core)==361
assert np.allclose(cen[central],lin.get_K()[1]+.5)
assert np.array_equal(inter,np.array(nonlin.get_oneBC_nodeid(40,40)))
# Quadrilateral Gauss rule on the 0.05-square cells. Equal quadrature weights.
signs=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float)
g=signs/np.sqrt(3.)
N=(1+signs[:,0]*g[:,0,None])*(1+signs[:,1]*g[:,1,None])/4
G=np.stack([signs[:,0]*(1+signs[:,1]*g[:,1,None]),signs[:,1]*(1+signs[:,0]*g[:,0,None])],axis=1)/.1
stencil=np.einsum('gki,gkj->gij',G,G)*.025**2
np.testing.assert_allclose(stencil.sum(0),lqua.get_elek(xy[ele[0]],1.),atol=1e-13)
vp=np.array([1.,3.,2.,4.])
np.testing.assert_allclose(np.einsum('g,gij->ij',1/(abs(N@vp)+.1),stencil),
                           nqua.get_elek(xy[ele[0]],0.,vp),atol=1e-13)

def pct(v,u):
    return float(100*np.linalg.norm(v-u)/np.linalg.norm(u))

def metrics(full,ref):
    """Percentage errors on complete nodal fields, using Q4 derivatives."""
    ref=np.asarray(ref).ravel()
    full=np.asarray(full).ravel()
    assert full.shape==ref.shape==(1681,)
    grad=lambda p:np.einsum('gki,ei->egk',G,p[ele])
    interp=lambda p:p[ele]@N.T
    return dict(node_pct=pct(full,ref),q4_pct=pct(interp(full),interp(ref)),
                gradient_pct=pct(grad(full),grad(ref)),core_node_pct=pct(full[core],ref[core]))

def weights(nl):
    path=source/('deeponet_nonlinear_darcy.pth' if nl else 'deeponet_linear_darcy.pth')
    # The official initialize() re-saves the linear checkpoint. Avoid that side
    # effect and explicitly restrict unpickling to the inspected model classes.
    allowed=[BaseNetwork,MIDeepONet,DeepONet,torch.nn.Sequential,torch.nn.Linear,torch.nn.Tanh]
    with torch.serialization.safe_globals(allowed):
        net=torch.load(path,map_location='cpu',weights_only=True)
    assert type(net) is (DeepONet if nl else MIDeepONet)
    don=ndon if nl else ldon
    don.DON_info.net=net.eval()
    don.DON_info.x_len=don.DON_info.y_len=1
    don.DON_info.r=0
    if not nl:don.DON_info.is_zeromean=False
    return don,hashlib.sha256(path.read_bytes()).hexdigest()

def data(name):
    if name=='nonlinear':
        f=np.load(source/'nonlinear_permeability/boundary_conditions_ex_4_4.npz')
        return None,np.r_[f['left_T_BC'],f['right_T_BC']]
    k=lin.get_K()[0]
    t=np.load(source/'linear_permeability/T_BC.npz')['T_BC']
    if name=='flip':k=np.flipud(k.reshape(20,20)).copy().ravel()
    elif name=='ellipse':
        # Rotate back by pi/4 about (1,1), with axes .4 and .15.
        x,y=(cen[central]-1.).T
        k=np.where((x+y)**2/(2*.4**2)+(y-x)**2/(2*.15**2)<=1,1000.,1.)
        t=np.repeat([2.5,-2.5],41)
    elif name!='linear':raise ValueError(name)
    return k,t

def assemble(k,x,boundary):
    """Full Q4 assembly, followed by exact left/right Dirichlet elimination."""
    coeff=np.ones((len(ele),4))
    coeff[central]=1./(abs(x[ele[central]]@N.T)+.1) if k is None else k[:,None]
    blocks=(coeff@stencil.reshape(4,16)).reshape(-1,4,4)
    H=sp.coo_matrix((blocks.ravel(),(np.repeat(ele,4,axis=1).ravel(),
                         np.tile(ele,(1,4)).ravel())),shape=(len(xy),)*2).tocsr()
    return H[free][:,free].tocsr(),-(H@boundary)[free],coeff

def picard_step(x_free,boundary):
    """A(x_old), b(x_old) for the nonlinear case. Pass None for a zero start."""
    boundary=np.asarray(boundary,dtype=float)
    assert boundary.shape==(len(xy),) and np.all(boundary[free]==0)
    if x_free is None:
        x=np.zeros_like(boundary)
    else:
        x=boundary.copy()
        x[free]=np.asarray(x_free).ravel()
    return assemble(None,x,boundary)[:2]

def fem(k,t):
    start=clock()
    boundary=np.zeros(len(xy))
    boundary[bc]=t
    x=np.zeros(len(xy))
    ta=ts=0.
    for i in range(200):
        a=clock()
        A,b,coeff=assemble(k,x,boundary)
        ta+=clock()-a
        a=clock()
        y=boundary.copy()
        y[free]=spsolve(A,b)
        ts+=clock()-a
        rel=np.linalg.norm(y-x)/np.linalg.norm(y)
        x=y
        if k is not None or rel<1e-12:break
    else:raise ArithmeticError('Picard convergence')
    elapsed=clock()-start
    assert np.linalg.norm(A@x[free]-b)/np.linalg.norm(b)<1.e-11
    assert np.max(np.abs((A-A.T).data),initial=0.)<1.e-12
    return x,A,b,boundary,coeff,dict(fem_companion_steps=i+1,
            fem_assembly_s=ta,fem_direct_s=ts,fem_total_s=elapsed)

def replay(k,t,don):
    """Original one_solver. Inputs are indexed directly, no plotting."""
    args=dict(node=xy[keep].tolist(),mesh=mesh.tolist(),T_BC=t,T_nodeid=to_small[bc].tolist(),
        q_BC=np.zeros(len(qidx)),q_nodeid=to_small[qidx],T_oneBC_nodeid_list=[to_small[inter].tolist()],
        don_element=don,k_fem_list=np.ones(len(mesh)),element_type='qua4',is_logging=True)
    module=nonlin if k is None else lin
    if k is not None:args['k_don_list']=[k]
    buffer=io.StringIO()
    start=clock()
    with contextlib.redirect_stdout(buffer):exterior=module.one_solver(**args)
    solve_s=clock()-start
    trace=[float(line.split(':')[-1]) for line in buffer.getvalue().splitlines() if 'magnitude' in line]
    assert len(trace)>0 and np.isfinite(exterior).all(),trace
    def reconstruct(points):
        net=don.DON_info.net
        z=exterior[to_small[inter]]
        mean=0. if k is None else z.mean()
        z=z-mean
        a=[z] if k is None else [k,z.astype('float32')]
        args={('branch_input'+str(i+1) if k is not None else 'branch_input'):q for i,q in enumerate(a)}
        args['trunk_input']=points
        xx=[]
        for name,q in args.items():
            mi=torch.tensor(net.config[name+'_min'])
            ma=torch.tensor(net.config[name+'_max'])
            u=(torch.tensor(q,dtype=torch.float32)-mi)/(ma-mi)
            xx.append(u.expand(len(points),-1))
        with torch.no_grad():
            out=net(torch.cat(xx,dim=1))
            mi=torch.tensor(net.config['output_min'])
            ma=torch.tensor(net.config['output_max'])
            return (out*(ma-mi)+mi).numpy().ravel().astype(float)+mean
    start=clock()
    full=np.zeros(len(xy))
    full[keep]=exterior
    full[core]=reconstruct(xy[core]-.5)
    decode_s=clock()-start
    # Reproduce original off-node sampling for the plotted interpolated norm.
    g=np.linspace(.025,.975,19)
    p=np.array(np.meshgrid(g,g)).reshape(2,-1).T
    display=reconstruct(p)
    pxy=np.vstack([p+.5,xy[keep]])
    vals=np.r_[display,exterior]
    return full,pxy,vals,dict(noem_solve_s=solve_s,noem_decode_s=decode_s,
                noem_total_s=solve_s+decode_s,noem_steps=len(trace),noem_last_step=trace[-1],
                noem_step_converged=trace[-1]<1e-3),trace

def plotting_metric(fem,pxy,vals,nl=False):
    gx=np.mgrid[0:2:300j,0:2:300j]
    obs=griddata(pxy,vals,tuple(gx),method='linear')
    if nl:
        sx=np.mgrid[0:2:20j,0:2:20j]
        obs=griddata(gx.reshape(2,-1).T,obs.ravel(),tuple(sx),method='linear')
    else:sx=gx
    return pct(obs,griddata(xy,fem,tuple(sx),method='linear'))

def original_fem(name,k,t):
    # Original visual_K mutates centers by +0.5 before get_k_list adds 0.5 again.
    if k is None:
        qk=nonlin.get_k_list(cen,*nonlin.get_K())
        assert np.array_equal(np.array(qk)==0,central)
        params={'is_logging':False}
    else:
        centers=lin.get_K()[1]
        centers+=.5
        qk=lin.get_k_list(cen,k,centers)
        params={}
    module=nonlin if k is None else lin
    args=dict(node=xy.tolist(),mesh=ele.tolist(),T_BC=t,T_nodeid=bc.tolist(),q_BC=np.zeros(len(qidx)),
            q_nodeid=qidx,k_list=qk,element_type='quad4',**params)
    start=clock()
    old=module.fem_solver.solver(**args)
    elapsed=clock()-start
    return old,dict(upstream_fem_s=elapsed,upstream_special_cells=int((np.array(qk)!=1).sum()),
                    upstream_special_in_center=int((np.array(qk)[central]!=1).sum()))

def run(name):
    key='darcy_'+name
    k,t=data(name)
    don,digest=weights(k is None)
    if k is None:don.get_k(np.zeros(80))
    else:don.get_k(np.zeros(80),k)
    ref,A,b,boundary,coeff,femtime=fem(k,t)
    full,pxy,vals,noemtime,trace=replay(k,t,don)
    sp.save_npz(dest/(key+'_A.npz'),A)
    np.savez_compressed(dest/(key+'_fields.npz'),b=b,ref=ref[free],noem=full[free],xy=xy,ele=ele,
                        free=free,mask=mask,boundary=boundary,coefficient_gauss=coeff,
                        full_noem_penalty=full,trace=trace)
    freefield=boundary.copy()
    freefield[free]=full[free]
    norm=np.linalg.norm
    row=dict(case=key,dof=A.shape[0],noem_outer_free=len(keep)-len(bc),
             nonlinear=k is None,sha256=digest,**femtime,**noemtime,**metrics(freefield,ref),
             relative_residual=float(norm(A@freefield[free]-b)/norm(b)),
             penalty_boundary_max=float(np.max(abs(full[bc]-t))),
             matched_visual_pct=plotting_metric(ref,pxy,vals,k is None),
             upstream_visual_pct=None,upstream_fem_s=None,upstream_special_cells=None,
             upstream_special_in_center=None,upstream_ref_vs_matched_pct=None)
    if name in ('linear','nonlinear'):
        old,other=original_fem(name,k,t)
        row.update(**other,upstream_visual_pct=plotting_metric(old,pxy,vals,k is None),
                   upstream_ref_vs_matched_pct=pct(old,ref))
    print(row,flush=True)
    (dest/(key+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf8')

def audit():
    """Recalculate reference solutions, decisions and full FEM equation defects."""
    rows=[]
    for fpath in sorted(dest.glob('darcy_*_fields.npz')):
        key=fpath.name[:-len('_fields.npz')]
        name=key[len('darcy_'):]
        saved=json.loads((dest/(key+'.json')).read_text(encoding='utf8'))
        A=sp.load_npz(dest/(key+'_A.npz'))
        f=np.load(fpath)
        k,t=data(name)
        ref,Ar,br,boundary,_,_=fem(k,t)
        assert np.allclose(ref[free],f['ref'],atol=1e-10,rtol=1e-10)
        assert np.max(abs((A-Ar).data),initial=0.)<1e-10
        np.testing.assert_allclose(br,f['b'],atol=1.e-10)
        full=boundary.copy()
        full[free]=f['noem']
        for field,val in metrics(full,ref).items():
            np.testing.assert_allclose(val,saved[field],rtol=1.e-8)
        model,digest=weights(k is None)
        assert digest==saved['sha256']
        cfg=model.DON_info.net.config
        out_count=None
        if k is not None:
            out_count=int(np.sum((k<np.array(cfg['branch_input1_min']))|
                                 (k>np.array(cfg['branch_input1_max']))))
        def defect(u):
            U,y=(A,f['b']) if k is not None else picard_step(u,boundary)
            return float(np.linalg.norm(U@u-y)/np.linalg.norm(y))
        r=dict(case=key,reference_residual=defect(f['ref']),
               noem_reassembled_residual=defect(f['noem']),
               K_inputs_outside_checkpoint_limits=out_count,
               converged_by_original_step_test=bool(f['trace'][-1]<1e-3))
        assert r['reference_residual']<1.e-10
        assert r['converged_by_original_step_test']==saved['noem_step_converged']
        rows.append(r)
    if rows:
        with (dest/'audit.csv').open('w',newline='',encoding='utf8') as fp:
            writer=csv.DictWriter(fp,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    if sys.argv[1:]==['--audit']:
        audit()
        sys.exit(0)
    for name in sys.argv[1:] or ['linear','flip','ellipse','nonlinear']:
        run(name)
        out=[json.loads(f.read_text(encoding='utf8')) for f in sorted(dest.glob('darcy_*.json'))]
        with (dest/'summary.csv').open('w',newline='',encoding='utf8') as s:
            writer=csv.DictWriter(s,fieldnames=out[0].keys())
            writer.writeheader()
            writer.writerows(out)
    (dest/'environment.json').write_text(json.dumps(dict(torch=str(torch.__version__),numpy=np.__version__,
           scipy=scipy.__version__,python=sys.version,threads=torch.get_num_threads()),indent=2),encoding='utf8')
    audit()
