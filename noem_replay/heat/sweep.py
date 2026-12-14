"""Fig. 5c. All ten released heat boundary sets, each with 20 paired samples."""
from pathlib import Path
import os,sys,hashlib,csv,json
here=Path(__file__).resolve().parent
source=here.parents[1]/'ncs_paper_compare/noem'
sys.path.insert(0,str(source))
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MPLBACKEND']='Agg'
os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
os.chdir(here)
systems=here/'systems'
tables=here/'tables'
for x in (systems,tables):x.mkdir(exist_ok=True)
import heat_bench as hb
from heat_bench import (np,sp,H,interp,assemble,rel,Frozen,geometry,now,noem_solve,getnet,torch)
from heat_transfer.multi_hole_problem.visualization import get_don_domain_results
def cases(n):
    fn=H/'multi_hole_problem/bc_set'/f'HoleNum_{n}BCs.npz'
    with np.load(fn) as z: values=np.hstack([z[k+'_T_BC_list'] for k in ('left','right')])
    assert values.shape==(20,30*n+2)
    return values,hashlib.sha256(fn.read_bytes()).hexdigest()
def last(model,z,medium,values,d=100):
    return get_don_domain_results(model.net,.8,.8,values,.15,don_visual_node_num=d,x0=medium[0]-.4,y0=medium[1]-.4,is_zeromean=True)
def save(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def calculate(n,model):
    data,sha=cases(n)
    case=f'heat_{n*n}'
    print('starting',case,flush=True)
    xy,tri,i,z,tz,j,h,c,mf,mn=geometry(n)
    print('mesh',case,len(xy),len(z),mf,mn,flush=True)
    tt=now()
    F=assemble(xy,tri)
    free=np.setdiff1d(np.arange(len(xy)),i)
    A=F[free][:,free].tocsr()
    C=-F[free][:,i]
    beta=1.e7*np.mean(abs(F.diagonal()))
    F[i,i]=beta
    aft=now()-tt
    tt=now()
    lu=sp.linalg.splu(F.tocsc())
    falt=now()-tt
    tt=now()
    G=assemble(z,tz)
    ant=now()-tt
    points=hb.sample_grid(1.5*n,c)
    P=interp(xy,points)
    gm,_=model.decode(z,np.zeros(h.shape),c,points)
    W=interp(z,points[~gm])
    L={d:interp(np.vstack([z,last(model,z,c[-1],np.zeros(64),d)[0]]),points) for d in (10,100)}
    rows=[]
    for sample,bc in enumerate(data):
        b=C@bc
        f=np.zeros(len(xy))
        f[i]=beta*bc
        tic=now();v=lu.solve(f);ft=now()-tic
        error=np.linalg.norm((F@v)[free])/np.linalg.norm(b)
        assert error<1.e-9
        rg=P@v
        tic=now()
        u,nit,update,eq=noem_solve(model,G,z,bc,j,h)
        nt=now()-tic
        tic=now()
        _,ng=model.decode(z,u[h],c,points)
        ng[~gm]=W@u
        dt=now()-tic
        ldata={}
        for d in (10,100):
            _,v0=last(model,z,c[-1],u[h[-1]],d)
            ldata[d]=L[d]@np.r_[u,v0.ravel()]
        if sample==0:
            ref=sp.linalg.spsolve(A,b)
            assert np.linalg.norm(A@ref-b)/np.linalg.norm(b)<1.e-9
            v2=v.copy()
            v2[i]=bc
            v2[free]=ref
            mask,node=hb.query(model,z,u,h,c,xy[free])
            sp.save_npz(systems/(case+'_A.npz'),A)
            sp.save_npz(systems/(case+'_P.npz'),P)
            np.savez_compressed(systems/(case+'_grid.npz'),points=points,reference=P@v2,noem=ng,mask=gm,penalty=P@v,last100=ldata[100],last10=ldata[10])
            np.savez_compressed(systems/(case+'_fields.npz'),b=b,ref=ref,noem=node,x=xy[free,0],y=xy[free,1],xy=xy,tri=tri,free=free,fixed=i,bc=bc,mask=mask,centres=c,outer_nodes=z,outer_triangles=tz,outer_T=u,interface=h)
            print('saved system',case,flush=True)
        rows.append(dict(n=n,holes=n*n,sample=sample,nf=len(xy),nn=len(z),FEM_free=len(free),NOEM_free=len(z)-len(j),pts=len(rg),
                         current_pct=100*rel(ldata[100],rg),last10_pct=100*rel(ldata[10],rg),all_pct=100*rel(ng,rg),
                         it=nit,converged=int(update<.001),update=update,euclidean_free_force=eq,FEM_residual=error,bc_sha256=sha,
                         mesh_FEM_s=mf,mesh_NOEM_s=mn,asm_FEM_s=aft,asm_NOEM_s=ant,lu_FEM_s=falt,solve_FEM_s=ft,solve_NOEM_s=nt,decode_all_s=dt))
        if (sample+1)%5==0:print(case,sample+1,rows[-1]['current_pct'],rows[-1]['all_pct'],flush=True)
        save(tables/(case+'.csv'),rows)
    print('done',case,flush=True)
if __name__=='__main__':
    model=Frozen(getnet())
    for k in sys.argv[1:]:calculate(int(k),model)

