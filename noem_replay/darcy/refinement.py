"""Reassemble Q1 weak forms on nested grids, holding physical inputs fixed."""
from inputs import *
import darcy_bench as db
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from time import perf_counter
import csv

def solve(key,n,z,variant='display'):
    r=n//40
    N=n+1
    assert r*40==n
    start=perf_counter()
    unit=np.arange(N*N,dtype=np.int32).reshape(N,N)
    q=unit[:-1,:-1].ravel()[:,None]+np.array([0,1,N+1,N],dtype=np.int32)
    bc=unit[:,[0,-1]].T.ravel()
    t=z['boundary'][z['bc']].reshape(2,41)
    boundary=np.zeros(N*N)
    boundary[bc]=np.concatenate([np.interp(np.arange(N)/r,np.arange(41),side) for side in t])
    force_bc=np.zeros(N*N)
    if variant=='flux':
        assert key=='d'
        force_bc[unit[[0,-1]].ravel()]=4/n
        force_bc[unit[[0,0,-1,-1],[0,-1,0,-1]]]*=.5
    free=unit[:,1:-1].ravel()
    mid=np.arange(n*n).reshape(n,n)[n//4:3*n//4,n//4:3*n//4].ravel()
    if key=='d':
        x,y=np.meshgrid((np.arange(n)+.5)*2/n-1,(np.arange(n)+.5)*2/n-1)
        k=np.where((x+y)**2/(2*.4**2)+(y-x)**2/(2*.15**2)<=1,1000.,1.).ravel()
    else:
        K=z['K']
        if variant=='code':
            K=np.load(pub/f'fig6{key}_q1.npz')['K_code'].T
        k=np.repeat(np.repeat(K,r,axis=0),r,axis=1).ravel()
    if n==40 and variant=='display':assert np.array_equal(z['K'].ravel(),k)
    if key=='e':assert not np.any(k[mid])
    state=boundary.copy()
    rows=np.repeat(q,4,axis=1).ravel()
    cols=np.tile(q,(1,4)).ravel()
    blocks=k[:,None]*db.stencil.sum(0).ravel()
    def assemble(u):
        if key=='e':
            kg=1/(abs(u[q[mid]]@db.N.T)+.1)
            blocks[mid]=kg@db.stencil.reshape(4,16)
        return coo_matrix((blocks.ravel(),(rows,cols)),shape=(N*N,N*N)).tocsr()
    for step in range(1,101):
        H=assemble(state)
        b=(force_bc-H@boundary)[free]
        X=spsolve(H[free][:,free],b)
        rel=np.linalg.norm(state[free]-X)/np.linalg.norm(X)
        state[free]=X
        if key!='e' or rel<1.e-11:break
    else:raise ArithmeticError
    if key=='e':H=assemble(state)
    force=H@state-force_bc
    residual=np.linalg.norm(force[free])/np.linalg.norm(b)
    assert residual<1.e-10
    if n==40:
        target=z['ref'] if variant=='display' else load('d_flux')['ref'] if variant=='flux' else np.load(pub/f'fig6{key}_q1.npz')['u_fem'].T.ravel()
        assert db.pct(state,target)<1.e-7
    return state.reshape(N,N),dict(panel=key,material=variant,n=n,n_free=len(free),iterations=step,
            residual=residual,energy=float(.5*state@(force+force_bc)),left_reaction=float(force[bc[:N]].sum()),
            net_reaction=float(force[bc].sum()),prescribed_load=float(force_bc.sum()),solve_s=perf_counter()-start)
def comparison(a,b):
    ratio=(b.shape[0]-1)//(a.shape[0]-1)
    a_interp=a
    # Exact Q1 prolongation on one nested refinement.
    assert ratio==2
    a_interp=np.empty_like(b)
    a_interp[::2,::2]=a
    a_interp[1::2,::2]=(a[:-1,:]+a[1:,:])/2
    a_interp[:,1::2]=(a_interp[:,:-1:2]+a_interp[:,2::2])/2
    def cell(v):
        return np.stack([v[:-1,:-1],v[:-1,1:],v[1:,1:],v[1:,:-1]],axis=-1).reshape(-1,4)
    A,B=cell(a_interp),cell(b)
    G=db.G.reshape(-1,4).T
    return dict(prev_nodes_pct=db.pct(a,b[::2,::2]),prev_L2_pct=db.pct(A@db.N.T,B@db.N.T),
                prev_grad_pct=db.pct(A@G,B@G))
if __name__=='__main__':
    rows=[]
    for variant,panels in [('display','bcde'),('code','bc'),('flux','d')]:
        for key in panels:
            z=load(key)
            fields={}
            for n in (40,80,160,320):
                U,row=solve(key,n,z,variant)
                if n>40:
                    row.update(comparison(P,U))
                    row['prev_energy_pct']=abs(rows[-1]['energy']/row['energy']-1.)*100
                row['vs40_nodes_pct']=db.pct(fields.get('u40',U),U[::n//40,::n//40])
                fields['u'+str(n)]=P=U
                rows.append(row)
                print(row,flush=True)
            np.savez_compressed(systems/f'{key}_{variant}_mesh.npz',**fields)
            with (here/'refinement.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[-1]))
                w.writeheader()
                w.writerows(rows)

