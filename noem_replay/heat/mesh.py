"""Check solution and Dirichlet energy under joint refinement of Gmsh P1 meshes."""
from sweep import *
def mesh(n,t):
    w=1.6 if n==1 else 4.5
    q=(np.arange(n)+.5)*w/n
    c=np.stack(np.meshgrid(q,q),-1).reshape(-1,2)
    a=.1/t
    r=(.01 if n==1 else .02)/t
    xy,tri,e=hb.fm.get_mesh(a,w,w,*c.T,[.15]*len(c),r)
    m=round(w/a)
    fixed=np.r_[e[3*m:],e[0],e[m:2*m+1]].astype(int)
    assert len(e)==4*m
    np.testing.assert_allclose(xy[fixed],np.c_[np.repeat([0.,w],m+1),np.r_[np.linspace(w,0,m+1),np.linspace(0,w,m+1)]],atol=5.e-8)
    free=np.setdiff1d(np.arange(len(xy)),fixed)
    K=assemble(xy,tri)
    return xy,tri,free,fixed,K,a,r
def run(n):
    names=['fig4b','fig4c'] if n==1 else ['fig5b']
    prev={}
    out=[]
    for t in ((1,2,4,8) if n==1 else (1,2,4)):
        xy,tri,free,fixed,K,outer,wall=mesh(n,t)
        A=K[free][:,free]
        C=-K[free][:,fixed]
        solver=sp.linalg.splu(A.tocsc())
        for ix,name in enumerate(names):
            with np.load(systems/f'{name}_mesh.npz') as z:edge=z['edge'].reshape(2,-1)
            with np.load(systems/f'{name}_xlsx_trace_100.npz') as z:
                pts=z['pts'];pub=z['pub_FEM'];original=z['FEM'];noem=z['NOEM'];full=z['full']
            if ix==0:P=interp(xy,pts)
            m=len(fixed)//2
            bc=np.r_[tuple(np.interp(np.linspace(0,1,m),np.linspace(0,1,len(g)),g) for g in edge)]
            b=C@bc
            v=np.empty(len(xy));v[fixed]=bc;v[free]=solver.solve(b)
            res=np.linalg.norm(A@v[free]-b)/np.linalg.norm(b)
            assert res<1.e-9
            ug=P@v
            J=.5*v@(K@v)
            check=name in prev
            df=100*rel(prev[name][0],ug) if check else None
            de=100*abs(prev[name][1]/J-1.) if check else None
            record=dict(panel=name,factor=t,h_outer=outer,h_hole=wall,nodes=len(xy),free_dof=len(free),triangles=len(tri),residual=res,energy=J,
                        previous_field_pct=df,previous_energy_pct=de,
                        published_FEM_vs_mesh_pct=100*rel(pub,ug),rerun_FEM_vs_mesh_pct=100*rel(original,ug),
                        rerun_NOEM_vs_mesh_pct=100*rel(noem,ug),rerun_full_vs_mesh_pct=100*rel(full,ug))
            print(record,flush=True);out.append(record)
            prev[name]=(ug,J)
            np.savez_compressed(systems/f'{name}_refine{t}.npz',field=ug,energy=J)
        del solver,K,A,P
    return out
if __name__=='__main__':save(tables/'mesh.csv',run(1)+run(3))

