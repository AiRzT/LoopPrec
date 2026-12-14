"""Check the original FEM solve on the accuracy meshes, separately from Fig. 5d."""
from sweep import *
from heat_transfer.fem_solver import fem_solver
from heat_transfer.multi_hole_problem.time_study import get_fourside_nodeid
def run(n):
    name='heat_'+str(n*n)
    w=n*1.5
    q=(np.arange(n)+.5)/n*w
    cx,cy=np.meshgrid(q,q)
    radii=[.15]*(n*n)
    bc=cases(n)[0][0]
    t=now()
    xy,tri,e=hb.fm.get_mesh(.1,w,w,cx.flatten(),cy.flatten(),radii,.02)
    tm=now()-t
    _,r,_,l=get_fourside_nodeid(e,15*n,15*n)
    fixed=np.r_[l,r]
    t=now()
    v=fem_solver.solver(xy,tri,bc,fixed,np.array([]),np.array([]),1,'tri3')
    ts=now()-t
    P=sp.load_npz(systems/f'{name}_P.npz')
    with np.load(systems/f'{name}_fields.npz') as d:
        np.testing.assert_allclose(xy,d['xy'])
        np.testing.assert_array_equal(tri,d['tri'])
        np.testing.assert_array_equal(fixed,d['fixed'])
    with np.load(systems/f'{name}_grid.npz') as d:
        err=100*rel(P@v,d['penalty'])
        assert err<1.e-6
    row=dict(n=n,holes=n*n,sample=0,wall=.02,nodes=len(xy),mesh_s=tm,FEM_s=ts,total_s=tm+ts,field_gap_pct=err)
    print(row,flush=True);return row
if __name__=='__main__':
    out=[]
    for n in (int(k) for k in sys.argv[1:]):
        out.append(run(n));save(tables/f'accuracy_fem_{sys.argv[1]}.csv',out)

