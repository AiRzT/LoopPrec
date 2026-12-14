"""Diagnostic for the extra loading suggested by the scatter data of panel d."""
from inputs import *
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix,load_npz,save_npz
from scipy.sparse.linalg import spsolve
from scipy.interpolate import griddata
import csv

def infer():
    z=load('d')
    xy=z['author'][:,:2]
    u=z['author'][:,2]
    x,y=xy.T
    tri=Delaunay(xy).simplices
    cx,cy=(xy[tri].mean(1)-1).T
    k=np.where((cx+cy)**2/(2*.4**2)+(cy-cx)**2/(2*.15**2)<=1,1000.,1.)
    v=np.concatenate((np.ones((len(tri),3,1)),xy[tri]),axis=2)
    area=np.linalg.det(v)*.5
    B=np.linalg.inv(v)[:,1:,:]
    local=np.einsum('nij,nik,n->njk',B,B,area*k)
    H=coo_matrix((local.ravel(),(np.repeat(tri,3,axis=1).ravel(),np.tile(tri,(1,3)).ravel())),shape=(len(x),len(x))).tocsr()
    r=H@u
    samples=[]
    force=np.zeros(len(x))
    for y0 in (0.,2.):
        inds=np.flatnonzero(np.isclose(y,y0,atol=1e-10))
        inds=inds[np.argsort(x[inds])]
        assert len(inds)==41 and np.allclose(np.diff(x[inds]),.05)
        force[inds]=.1
        force[inds[[0,-1]]]=.05
        obs=r[inds[1:-1]]/.05
        print('y',y0,'estimated outward K grad(u) dot n, median',np.median(obs))
        for i,q in zip(inds[1:-1],obs):samples.append(dict(x=x[i],y=y[i],inferred_q=q))
    with (here/'flux_diagnostic.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(samples[0]))
        w.writeheader()
        w.writerows(samples)
    free=np.flatnonzero((x>1e-9)&(x<2.-1e-9))
    bound=np.where(x<1e-9,2.5,np.where(x>2.-1e-9,-2.5,0.))
    U=bound.copy()
    U0=bound.copy()
    U[free]=spsolve(H[free][:,free],(force-H@bound)[free])
    U0[free]=spsolve(H[free][:,free],(-H@bound)[free])
    rel=lambda a,b:100*np.linalg.norm(a-b)/np.linalg.norm(b)
    print('P1 reconstruction, author-node errors zero/flux %',rel(U0,u),rel(U,u))
    np.savez_compressed(systems/'d_inferred_p1.npz',xy=xy,tri=tri,K=k,no_flux=U0,flux=U,author=u)
    A=load_npz(systems/'d_A.npz')
    f=np.zeros(1681)
    f.reshape(41,41)[[0,-1],:]=.1
    f.reshape(41,41)[[0,0,-1,-1],[0,-1,0,-1]]*=.5
    z['b']+=f[z['free']]
    z['x']=spsolve(A,z['b'])
    z['ref'][z['free']]=z['x']
    z['force']=f
    np.savez_compressed(systems/'d_flux.npz',**z)
    save_npz(systems/'d_flux_A.npz',A)
    print('Q1 40 mesh zero/flux errors %',*[rel(griddata(z['xy'],v,xy),u) for v in (load('d')['ref'],z['ref'])])

if __name__=='__main__':infer()
