"""Audit the numerical source data of NCS doi:10.1038/s43588-026-00974-2.
Run after fetch.py. No training and no solver timings are generated here.
"""
from pathlib import Path
import csv
import openpyxl
import numpy as np
from scipy.interpolate import griddata
from scipy.integrate import solve_ivp

D=Path(__file__).resolve().parent
def read(i):
    return openpyxl.load_workbook(D/f'fig{i}.xlsx',read_only=True,data_only=True)
def line(row):
    return np.array([float(str(x).strip(' []')) for x in row if x is not None])
def save(name,rows):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def error_pct(u,v):
    assert u.shape==v.shape and np.isfinite(u).all() and np.isfinite(v).all()
    return 100*np.linalg.norm(u-v)/np.linalg.norm(v)
def one():
    def a(x):
        return .8+.5*np.sin(32*np.pi*x)
    sol=solve_ivp(lambda x,y:[1/a(x),.5*x/a(x)],(0,1),[0.,0.],dense_output=True,
                  method='DOP853',rtol=1.e-12,atol=1.e-14,max_step=.001)
    assert sol.success
    c=sol.y[1,-1]/sol.y[0,-1]
    evidence=[]
    for sheet in read(3):
        rows=list(sheet.values)
        if sheet.title=='Fig3d':
            r,q=[line(rows[i]) for i in (1,3)]
            print(sheet.title,'pairs',len(r),'R2',np.corrcoef(r,q)[0,1]**2)
            continue
        deriv=sheet.title=='Fig3c'
        for method,(ix,iy) in [('FEM',(2,4)),('NOEM',(7,9)),('NOEM_hc',(12,14) if deriv else (16,18))]:
            x,u=[line(rows[k-1]) for k in (ix,iy)]
            p=sol.sol(x)
            ref=(c-.5*x)/a(x) if deriv else c*p[0]-p[1]
            evidence.append(dict(panel=sheet.title,quantity='du_dx' if deriv else 'u',
                 method=method,points=len(x),relative_error_pct=error_pct(u,ref)))
    print(evidence)
    save('fig3_vs_integral.csv',evidence)
def multi():
    book=read(5)
    c=list(book['Fig.5C'].values)
    d=list(book['Fig.5D'].values)[1:]
    out=[];e_all=[]
    for i,(holes,fem,noem) in enumerate(d):
        row=dict(holes=holes,published_fem_s=fem,published_noem_s=noem,
              online_ratio=fem/noem,one_including_offline=fem/(noem+477),
              first_faster_count=int(np.floor(477/(fem-noem)))+1 if fem>noem else None,
              count=0,mean_pct=None,population_std_pct=None,max_pct=None,
              label_mean_pct=None,label_std_pct=None)
        if i:
            j=3*(i-1)
            assert holes==c[j][1]
            e=100*line(c[j+1])
            assert len(e)==20
            row.update(count=len(e),mean_pct=e.mean(),population_std_pct=e.std(),max_pct=e.max(),
                label_mean_pct=100*float(c[j][2].split('=')[1]),
                label_std_pct=100*float(c[j][3].split('=')[1]))
            e_all.extend(e)
        out.append(row)
    print('Fig.5C count,mean,max (%)',len(e_all),np.mean(e_all),max(e_all))
    save('fig5_costs_errors.csv',out)
def interpolate(data,X,Y,mask):
    fields=griddata(data[:,:2],data[:,2],(X,Y),method='linear')
    return fields[~mask]
def single9():
    out=[]
    for sh in read(4):
        r=list(sh.values)
        x,y=np.mgrid[.04:1.56:500j,.04:1.56:500j]
        mask=(x-.8)**2+(y-.8)**2<=.15**2
        for label,n0 in [('FEM',2),('NOEM_hc',8),('NOEM',14 if sh.title=='Fig.4b' else 15)]:
            z=np.column_stack([line(r[i-1]) for i in (n0,n0+2,n0+4)])
            val=interpolate(z,x,y,mask)
            if label=='FEM':ref=val
            else:
                out.append(dict(panel=sh.title,method=label,grid_side=500,pts=len(val),
                                error_vs_FEM_pct=error_pct(val,ref)))
    v=np.array(list(read(5)['Fig.5B'].values)[1:],dtype=float)
    x,y=np.mgrid[0:4.5:300j,0:4.5:300j]
    mask=(x%1.5-.75)**2+(y%1.5-.75)**2<=.15**2
    for label,j in [('FEM',1),('NOEM',6)]:
        z=v[:,j:j+3]
        z=z[np.isfinite(z).all(1)]
        print(label,len(z))
        val=interpolate(z,x,y,mask)
        if label=='FEM':ref=val
        else:
            out.append(dict(panel='Fig.5B',method=label,grid_side=300,pts=len(val),error_vs_FEM_pct=error_pct(val,ref)))
    save('fig4_fig5_fields.csv',out)
    print(out)
def darcy():
    out=[]
    for s in read(6):
        panel=s.title.strip()[-1]
        f=[];n=[]
        for row in s.iter_rows(min_row=2,values_only=True):
            for j,lst in [(-6,f),(-2,n)]:
                if row[j] is None or row[j+1] is None:continue
                x,y=str(row[j]).strip(' []()').replace(',',' ').split()
                lst.append([float(x),float(y),float(str(row[j+1]).strip(' []'))])
        f=np.array(f);n=np.array(n)
        if panel in 'BC':
            X,Y=np.mgrid[0:2:300j,0:2:300j]
            assert np.allclose(n[:,:2],np.c_[X.ravel(),Y.ravel()])
            assert np.allclose(f[:,:2],np.array([[i/20,j/20] for j in range(41) for i in range(41)]))
        ref=griddata(f[:,:2],f[:,2],n[:,:2],method='linear')
        e=error_pct(n[:,2],ref)
        out.append(dict(panel=panel,method='NOEM',fem_points=len(f),noem_points=len(n),error_vs_FEM_pct=e))
        print(out[-1],flush=True)
    save('fig6_fields.csv',out)

def centers(n):
    # Match node placement and summation order in the released Q1 code.
    size=1. if n==20 else 2.
    v=np.array([[j*size/n,i*size/n] for i in range(n+1) for j in range(n+1)])
    idx=np.array([[i*(n+1)+j,i*(n+1)+j+1,(i+1)*(n+1)+j+1,(i+1)*(n+1)+j]
                  for i in range(n) for j in range(n)])
    return v[idx].mean(axis=1)
def q1_res(k,u):
    ue=np.array([u[:-1,:-1],u[1:,:-1],u[1:,1:],u[:-1,1:]])
    res=np.zeros_like(u)
    for j,(x,y) in enumerate([(0,0),(1,0),(1,1),(0,1)]):
        res[x:x+40,y:y+40]+=k*(4*ue[j]-ue[(j+1)%4]-ue[(j+3)%4]-2*ue[(j+2)%4])/6
    return np.linalg.norm(res[1:-1,:])
def q1_dirichlet(k,u):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    q=np.array([[4,-1,-2,-1],[-1,4,-1,-2],[-2,-1,4,-1],[-1,-2,-1,4]],float)/6
    v=np.arange(41*41).reshape(41,41)
    g=v[:-1,:-1].ravel()[:,None]+np.array([0,41,42,1])
    a=coo_matrix(((k.ravel()[:,None,None]*q).ravel(),
                 (np.repeat(g,4,axis=1).ravel(),np.tile(g,(1,4)).ravel())),shape=(1681,1681)).tocsr()
    d=v[[0,-1]].ravel(); free=v[1:-1].ravel()
    r=u.copy()
    r.ravel()[free]=spsolve(a[free][:,free],-a[free][:,d]@u.ravel()[d])
    assert q1_res(k,r)<1.e-10
    return r
def check_darcy():
    from ast import literal_eval
    from itertools import islice
    # visual_K mutates the same array as get_k_list, both add 0.5.
    local=centers(20)
    local+=.5
    local+=.5
    out=[]
    for s in read(6):
        panel=s.title[-1]
        if panel not in 'BC':continue
        k=np.ones((40,40)); u=np.zeros((41,41)); raw=[]
        rows=iter(s.values);next(rows)
        xy=[];sol=[]
        for row in islice(rows,1681):
            xy.append(literal_eval(row[4]))
            sol.append(row[9])
            if row[0]:
                i,j=np.rint(np.mean(literal_eval(row[0]),axis=0)*20-.5).astype(int)
                k[i,j]=row[1]
                raw.append(row[1])
            i,j=np.rint(np.array(literal_eval(row[4]))*20).astype(int)
            u[i,j]=row[5]
        assert len(raw)==1600 and np.array_equal(k[10:30,10:30].T.ravel(),raw[:400])
        lookup=dict(zip(map(tuple,local),raw[:400]))
        kr=np.array([lookup.get(tuple(p),1.) for p in centers(40)]).reshape(40,40).T
        sol.extend(row[9] for row in rows)
        xf,yf=np.mgrid[0:2:300j,0:2:300j]
        v=q1_dirichlet(k,u)
        v_code=q1_dirichlet(kr,u)
        ref=griddata(np.array(xy),v.T.ravel(),(xf,yf),method='linear')
        out.append(dict(panel=panel,displayed_cells=int(np.sum(k!=1)),code_cells=int(np.sum(kr!=1)),
                        displayed_free_res_norm=q1_res(k,u),code_free_res_norm=q1_res(kr,u),
                        code_vs_fem_node_pct=error_pct(v_code,u),fem_vs_displayed_node_pct=error_pct(u,v),
                        noem_vs_displayed_grid_pct=error_pct(np.array(sol),ref.ravel())))
        # Arrays use [x_index, y_index], right / left BC in increasing y order.
        np.savez_compressed(D/f'fig6{panel.lower()}_q1.npz',K_display=k,K_code=kr,
                            u_fem=u,u_display=v,left=u[0,:],right=u[-1,:])
    print(out)
    save('fig6_q1_check.csv',out)

if __name__=='__main__':
    one();multi();single9();darcy();check_darcy()

