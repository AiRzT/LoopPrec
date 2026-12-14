"""Execute each release's unchanged nonlinear_permeability.main.run in its own process."""
from pathlib import Path
import tempfile,sys,os,zipfile,hashlib,io,json,time,shutil,contextlib
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['MPLBACKEND']='Agg'
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
archive=root.parents[1]/'zenodo_18678157.zip'
git=root.parents[2]/'ncs_paper_compare'/'noem'/'upstream'
inputs=root.parent/'systems'
delta={'darcy_flow/fem_solver_nonlinear_darcy/element/don_element_nonlinear_darcy.py',
       'darcy_flow/fem_solver_nonlinear_darcy/element/quaelement.py',
       'darcy_flow/nonlinear_permeability/main.py'}
def hash_bytes(b):return hashlib.sha256(b).hexdigest()
def stage(folder,version):
    data=archive.read_bytes()
    assert hashlib.md5(data).hexdigest()=='b70df6c3d3ec8e0019277798ac6b7622'
    out={'archive_sha256':hash_bytes(data),'version':version,'changed':{}}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.namelist():
            rel=member.removeprefix('noem-main/')
            if not rel.startswith(('darcy_flow/','src/')): continue
            if not rel.endswith(('.py','.pth','ex_4_4.npz')):continue
            assert '..' not in Path(rel).parts
            src=z.read(member)
            original=(git/rel).read_bytes()
            if src!=original:
                out['changed'][rel]=dict(zenodo=hash_bytes(src),github=hash_bytes(original))
            if rel.endswith(('deeponet_nonlinear_darcy.pth','ex_4_4.npz')):
                assert src==original
                out[rel]=hash_bytes(src)
            if rel.endswith('.py'):
                path=folder/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(src if version=='zenodo' else original)
        assert set(out['changed'])==delta,out['changed']
    return out
def execute(version,case,folder):
    out=stage(folder,version)
    sys.path.insert(0,str(folder))
    import numpy as np
    import torch
    from src.util.fcnn import BaseNetwork
    from src.util.deeponet import DeepONet
    from darcy_flow.nonlinear_permeability import main
    from darcy_flow.fem_solver_nonlinear_darcy.element import don_element_nonlinear_darcy as don
    from darcy_flow.fem_solver_nonlinear_darcy import don_solver
    import matplotlib.pyplot as plt
    import warnings
    warnings.filterwarnings('ignore',message='FigureCanvasAgg is non-interactive.*')
    warnings.filterwarnings('ignore',message='To copy construct from a tensor.*')
    torch.set_num_threads(1)
    for module in (main,main.fem_solver.element,don,don_solver.element):
        assert Path(module.__file__).relative_to(folder).as_posix() in delta
    z=np.load(inputs/'e.npz')
    given=z['author'][z['bc'],2]
    demo_path=git/'darcy_flow/nonlinear_permeability/boundary_conditions_ex_4_4.npz'
    demo=np.load(demo_path)
    t=np.r_[demo['left_T_BC'],demo['right_T_BC']]
    out.update(case=case,max_abs_demo_vs_source_bc=float(np.max(abs(t-given))),torch=str(torch.__version__))
    local=main.BASE_DIR/'boundary_conditions_ex_4_4.npz'
    if case=='published':
        np.savez(local,left_T_BC=given[:41],right_T_BC=given[41:])
        t=given
    elif case=='demo':shutil.copyfile(demo_path,local)
    else:raise ValueError(case)
    dest=root/(version+'_'+case)
    dest.mkdir(exist_ok=True)
    state={}
    original_diff=main.visualization.plot_2d_diff_contour
    original_recover=main.visualization.plot_2d_diff_contour2
    def capture(*a,**kw):
        state.update(xy=kw['node1'],fem=kw['results1'],noem_pts=kw['node2'],noem_value=kw['results2'])
        p,u=original_recover(*a,**kw)
        state['noem_grid']=u.reshape(300,300)
        return p,u
    def metric(*a,**kw):
        err=original_diff(*a,**kw)
        out['author_metric_pct']=float(100*err)
        return err
    main.visualization.plot_2d_diff_contour2=capture
    main.visualization.plot_2d_diff_contour=metric
    def observe(obj,name,tag):
        func=getattr(obj,name)
        def call(*a,**kw):
            if tag=='fem':state['K']=np.array(kw['k_list'])
            start=time.perf_counter()
            log=io.StringIO()
            with contextlib.redirect_stdout(log):result=func(*a,**kw)
            out[tag+'_seconds']=time.perf_counter()-start
            out[tag+'_trace']=[float(line.split(':')[-1]) for line in log.getvalue().splitlines() if 'magnitude' in line]
            print(version,case,tag,out[tag+'_trace'],flush=True)
            return result
        setattr(obj,name,call)
    observe(main,'one_solver','noem')
    observe(main.fem_solver,'solver','fem')
    safe=[DeepONet,BaseNetwork,torch.nn.Linear,torch.nn.Tanh,torch.nn.Sequential]
    with torch.serialization.safe_globals(safe):
        main.run(net_name=str(git/'darcy_flow/deeponet_nonlinear_darcy.pth'),results_name=str(dest/'combined.png'))
    plt.close('all')
    assert np.allclose(state['xy'],z['xy'])
    assert state['noem_value'].shape==(1681,)
    assert np.allclose(state['noem_pts'][361:],z['xy'][np.setdiff1d(np.arange(1681),z['core'])])
    assert (state['K']==0).sum()==(255 if version=='zenodo' else 400)
    full=np.zeros(1681)
    full[np.setdiff1d(np.arange(1681),z['core'])]=state['noem_value'][361:]
    for i in z['core']:
        full[i]=main.visualization.get_don_results(net=don.DON_info.net,
                    trunk_input=torch.tensor(z['xy'][i]-.5),branch_input=full[z['inter']]).item()
    state.update(noem=full,bc=t)
    assert np.max(abs(full[z['bc']]-t))<1.e-5
    assert np.max(abs(state['fem'][z['bc']]-t))<1.e-5
    np.savez_compressed(dest/'fields.npz',**state)
    (dest/'metadata.json').write_text(json.dumps(out,indent=2))
    print(version,case,out['author_metric_pct'],flush=True)
if __name__=='__main__':
    version=sys.argv[1]
    assert version in ['zenodo','github']
    for case in sys.argv[2:] or ['published','demo']:
        with tempfile.TemporaryDirectory(dir=root) as folder:
            execute(version,case,Path(folder))
            # Each invocation uses a freshly isolated module path.
            for mod in list(sys.modules):
                if mod in ['src','darcy_flow'] or mod.startswith(('src.','darcy_flow.')): del sys.modules[mod]

