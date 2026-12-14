"""Check the panel e reference against candidate assignments of the nonlinear material."""
from inputs import *
import darcy_bench as db
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from unittest.mock import patch
import csv
import io,contextlib
def run():
    z=load('e')
    raw=z['author'][:,2]
    rows=[]
    coords=db.nonlin.get_K()[1]
    t=db.data('nonlinear')[1]
    print('demo_bc_vs_author_nodes_max_abs',max(abs(t-raw[db.bc])))
    t=raw[db.bc].copy()
    for method in ['display','exact','shift']:
        if method=='display':mask=db.central.copy()
        else:
            centers=coords+.5 if method=='exact' else coords+.5+.5
            lookup={tuple(v) for v in centers}
            mask=np.array([tuple(v) in lookup for v in db.cen])
        with patch.object(db,'central',mask):
            A,b,_=db.assemble(None,raw,z['boundary'])
            rho=np.linalg.norm(A@raw[db.free]-b)/np.linalg.norm(b)
            u,_,_,_,_,stats=db.fem(None,z['boundary'][db.bc])
        row=dict(method=method,n_nonlinear=int(sum(mask)),n_external=int(sum(mask&~db.central)),
            reassembled_relative_residual=rho,vs_author_nodes_pct=db.pct(u,raw))
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            original=db.nonlin.fem_solver.solver(node=db.xy.tolist(),mesh=db.ele.tolist(),T_BC=t,
              T_nodeid=db.bc.tolist(),q_BC=np.zeros(len(db.qidx)),q_nodeid=db.qidx,
              k_list=(~mask).astype(float),element_type='quad4',is_logging=True)
        trace=[float(line.split(':')[-1]) for line in buf.getvalue().splitlines() if 'magnitude' in line]
        row.update(upstream_vs_author_nodes_pct=db.pct(original,raw),
            upstream_last_step=trace[-1],upstream_steps=len(trace))
        print(row)
        rows.append(row)
        np.savez_compressed(systems/f'e_{method}_audit.npz',nonlinear_cells=mask,u=u,original=original,trace=trace)
    with (here/'nonlinear_audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':run()
