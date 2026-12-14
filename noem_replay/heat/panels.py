"""Run author FEM and NOEM on XLSX boundary traces and original NPZ files."""
from sweep import *
sys.path.insert(0,str(source/'published'))
import audit
from heat_transfer.fem_solver import meshing,don_solver,fem_solver
from heat_transfer.single_hole_problem import get_don_mesh,visualization

def trace(arr,w):
    rows=[]
    for x in (0.,w):
        f=arr[np.isclose(arr[:,0],x)]
        r=f[np.argsort(f[:,1])]
        rows.append(r[::(1 if x else -1),2])
    return np.concatenate(rows)

def original(sh):
    r=list(sh.values)
    return [np.column_stack([audit.line(r[i-1]) for i in (n,n+2,n+4)]) for n in (2,14 if sh.title=='Fig.4b' else 15,8)]
def original9():
    n=np.array(list(audit.read(5)['Fig.5B'].values)[1:],dtype=float)
    for j in (1,6):
        f=n[:,j:j+3]
        yield f[np.isfinite(f).all(1)]
def run(model):
    out=[]
    for ix,sh in enumerate(list(audit.read(4))+[None],1):
        n=1 if ix<3 else 3
        name='fig4b' if ix==1 else ('fig4c' if ix==2 else 'fig5b')
        w=1.6 if n==1 else 4.5
        published=original(sh) if sh else list(original9())
        print('start',name,flush=True)
        edge=trace(published[0],w)
        if n==1:
            with np.load(H/'single_hole_problem'/f'bc{ix}.npz') as data:
                released=np.r_[data['left_T_BC'],data['right_T_BC']][None,:]
            xy,tri,outer=meshing.get_mesh(.1,1.6,1.6,.15,.01)
            z,tz,border,h=get_don_mesh.generate_mesh(.1,1.6,1.6,.8,.8,.8,.8,.05)
            h=np.asarray(h,int)[None,:]
            c=np.array([[.8,.8]])
            bounds={'published_audit':.04,'code':.1}
        else:
            released=cases(n)[0]
            _,_,_,z,tz,j,h,c,*_=geometry(3)
            xy,tri,outer=hb.fm.get_mesh(.1,w,w,*c.T,[.15]*9,.01)
            bounds={'code':0.}
            counts=np.histogram2d(*published[1][(np.abs(published[1][:,:2]%1.5-.75)<.39999).all(1),:2].T,bins=np.arange(4)*1.5)[0]
            print('NOE interior points',counts)
        i=hb.boundary(xy,outer,w)
        if n==1:j=hb.boundary(z,border,w)
        minidx=int(np.argmin(np.linalg.norm(released-edge,axis=1)))
        bcs=[('xlsx_trace',edge)]
        if n==1:bcs.append(('npz',released[0]))
        np.savez_compressed(systems/f'{name}_mesh.npz',xy=xy,tri=tri,i=i,z=z,tz=tz,j=j,h=h,c=c,edge=edge)
        for origin,bc in bcs:
            ref=fem_solver.solver(xy,tri,bc,i,[],[],1,'tri3')
            if n==1:u=don_solver.one_solver(z,tz,bc,j,[],[],h[0],hb.don_element,1,'tri3')
            else:u,_=hb.don_solver_v3.one_solver(z,tz,bc,j,[],[],list(h),hb.don_element,1,'tri3')
            for resolution in ((100,) if n==1 else (10,100)):
                if n==1:p,v=visualization.get_don_domain_results(model.net,.8,.8,u[h[0]],.15,don_visual_node_num=resolution,x0=.4,y0=.4,is_zeromean=True)
                else:p,v=last(model,z,c[-1],u[h[-1]],resolution)
                for kind,a in bounds.items():
                    t=np.linspace(a,w-a,500 if n==1 else 300)
                    pts=np.stack(np.meshgrid(t,t),-1).reshape(-1,2)
                    pts=pts[((pts[:,None,:]-c)**2).sum(axis=2).min(axis=1)>.15**2]
                    grid=[interp(s[:,:2],pts)@s[:,2] for s in published]
                    gf=interp(xy,pts)@ref
                    gn=interp(np.vstack([z,p]),pts)@np.r_[u,v.ravel()]
                    _,allholes=hb.query(model,z,u,h,c,pts)
                    row=dict(panel=name,BC=origin,view=kind,resolution=resolution,points=len(pts),
                             published_FEM_nodes=len(published[0]),published_NOEM_nodes=len(published[1]),
                             rerun_FEM_nodes=len(xy),rerun_NOEM_nodes=len(z)+len(p),wall=.01,
                             trace_diff_between_published_models_pct=100*rel(trace(published[1],w),edge),
                             closest_npz=minidx,closest_npz_vs_trace_pct=100*rel(released[minidx],edge),
                             negative_npz_vs_trace_pct=100*rel(-released[minidx],edge),
                             published_NOEM_vs_FEM_pct=100*rel(grid[1],grid[0]),
                             published_hc_vs_FEM_pct=100*rel(grid[2],grid[0]) if n==1 else '',
                             rerun_FEM_vs_published_pct=100*rel(gf,grid[0]),rerun_NOEM_vs_published_pct=100*rel(gn,grid[1]),
                             rerun_NOEM_vs_FEM_pct=100*rel(gn,gf),rerun_full_vs_FEM_pct=100*rel(allholes,gf))
                    print(row,flush=True)
                    out.append(row);save(tables/'panels.csv',out)
                    if kind=='code':
                        np.savez_compressed(systems/f'{name}_{origin}_{resolution}.npz',bc=bc,ref=ref,u=u,pts=pts,FEM=gf,NOEM=gn,full=allholes,pub_FEM=grid[0],pub_NOEM=grid[1])
if __name__=='__main__':run(Frozen(getnet()))
