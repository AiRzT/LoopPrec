"""Global NOEM solves using independent vanilla and hard-boundary models."""
from pathlib import Path
import os,sys
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from sweep import *
from train import D,load,factor
import matplotlib.tri as mtri

class Projected(Frozen):
    """Ablation: differentiate through mean subtraction, Pq and PKP."""
    def evaluate(self,u,mode):
        r=super().evaluate(u,mode)
        if mode=='q':return r-r.mean(axis=1,keepdims=True)
        r=r-r.mean(axis=1,keepdims=True)
        return r-r.mean(axis=2,keepdims=True)

class Hard(Frozen):
    def __init__(self):
        self.base=load()
        self.net=load('hc')
        with np.load(D/'gp_fem.npz') as d:
            self.xy=d['xy'];self.tri=d['tri'];self.edge=d['edge']
        self.find=mtri.Triangulation(*self.xy.T,triangles=self.tri).get_trifinder()
        p=self.xy[self.tri]
        self.inv=np.linalg.inv(np.concatenate((p,np.ones((*p.shape[:2],1))),axis=2))
        self.nodal=np.zeros((len(self.xy),128))
        self.nodal[:,64:]=self.base.trunk_net(torch.as_tensor((self.xy-.4)/.4,dtype=torch.float32)).numpy()
        self.nodal[self.edge,:64]=np.eye(64)
        self.nodal[self.edge,64:]=0
        # The P1 correction and residual-network gradients form a fixed quadrature basis.
        a=(torch.arange(50)+.5)*.8/50
        q=torch.cartesian_prod(a,a)
        q=q[(q-.4).square().sum(1)>=.15**2]
        cells=self.cells(q.numpy())
        dp=self.inv[cells,:2]@self.nodal[self.tri[cells]]
        def residual(x):
            y=(x-.4)/.4
            return self.net.trunk_net(y)*(1-y[0]**2)*(1-y[1]**2)
        dr=torch.vmap(torch.func.jacfwd(residual))(q).transpose(1,2)
        Q=torch.cat((torch.from_numpy(dp),dr.double()),2).reshape(-1,192)
        self.gram=(Q.T@Q)*((.8**2-np.pi*.15**2)/len(q))
        def energy(x):
            # Differentiating the complete hard-constrained ansatz includes the mean projection.
            u=x-x.mean()
            f=torch.cat((u,self.base.branch_net(u),self.net.branch_net(u))).double()
            return .5*torch.dot(f,self.gram@f)
        self.q=torch.vmap(torch.func.grad(energy))
        self.k=torch.vmap(torch.func.jacrev(torch.func.grad(energy)),chunk_size=8)
        with np.load(D/'gp_fem.npz') as d:
            g=d['bc'][-1:]
        np.testing.assert_allclose(self.q(torch.as_tensor(g,dtype=torch.float32)).sum().item(),0.,atol=1e-5)
        _,v=self.decode(None,g,None,None,edge=True)
        np.testing.assert_allclose(v,g.ravel(),atol=5e-6)
    def cells(self,p):
        c=self.find(*p.T)
        assert (c>=0).all()
        return c
    @torch.no_grad()
    def decode(self,z,values,centres,points,edge=False):
        if edge:
            mask=np.ones(64,bool);pts=self.xy[self.edge];idx=np.zeros(64,int)
        else:
            n=round(len(centres)**.5)
            width=centres[0,0]*2
            ij=np.clip((points/width).astype(int),0,n-1)
            idx=ij[:,0]+n*ij[:,1]
            off=points-centres[idx]
            mask=np.max(np.abs(off),axis=1)<.4-1e-11
            pts=off[mask]+.4
            idx=idx[mask]
        mean=values.mean(axis=1,keepdims=True)
        g=torch.as_tensor(values-mean,dtype=torch.float32)
        co=torch.cat((g,self.base.branch_net(g)),dim=1).numpy()
        nodal=co@self.nodal.T
        c=self.cells(pts)
        W=np.einsum('ni,nij->nj',np.c_[pts,np.ones(len(pts))],self.inv[c])
        b=(nodal[idx[:,None],self.tri[c]]*W).sum(1)
        x=torch.as_tensor((pts-.4)/.4,dtype=torch.float32)
        r=(self.net.trunk_net(x)*self.net.branch_net(g)[idx]).sum(1)*factor(x)
        val=np.zeros(len(mask))
        val[mask]=b+r.numpy()+mean[idx,0]
        return mask,val
def panels(net,tag):
    rows=[]
    for name in ('fig4b','fig4c','fig5b'):
        with np.load(systems/f'{name}_mesh.npz') as d:
            z,tz,j,h,c,bc=[d[k] for k in ('z','tz','j','h','c','edge')]
        with np.load(systems/f'{name}_xlsx_trace_100.npz') as d:
            pts,FEM,paper=[d[k] for k in ('pts','FEM','pub_FEM')]
        fine=8 if name.startswith('fig4') else 4
        with np.load(systems/f'{name}_refine{fine}.npz') as d:fine_ref=d['field']
        u,it,update,eq=noem_solve(net,assemble(z,tz),z,bc,j,h)
        _,val=hb.query(net,z,u,h,c,pts)
        row=dict(panel=name,model=tag,iterations=it,update=update,converged=int(update<.001),free_force_norm=eq,
                 vs_rerun_FEM_pct=100*rel(val,FEM),vs_published_FEM_pct=100*rel(val,paper),vs_refined_FEM_pct=100*rel(val,fine_ref))
        print(row,flush=True);rows.append(row)
        np.savez_compressed(systems/f'{name}_{tag}.npz',T=u,grid=val)
    save(tables/f'panels_{tag}.csv',rows)
def sweep(net,tag,n):
    name='heat_'+str(n*n)
    with np.load(systems/f'{name}_fields.npz') as d:
        z,tz,h,c,xy,tri,i=[d[k] for k in ('outer_nodes','outer_triangles','interface','centres','xy','tri','fixed')]
    with np.load(systems/f'{name}_grid.npz') as d:
        pts=d['points'];mask=d['mask'];p0=d['penalty']
    j=np.concatenate([np.where(z[:,0]==x)[0][np.argsort(z[z[:,0]==x,1])[::(1 if x else -1)]] for x in (0.,1.5*n)])
    np.testing.assert_allclose(z[j],xy[i],atol=1.e-8)
    P=sp.load_npz(systems/f'{name}_P.npz')
    W=interp(z,pts[~mask])
    G=assemble(z,tz)
    K=assemble(xy,tri);beta=1.e7*np.mean(abs(K.diagonal()))
    K[i,i]=beta;lu=sp.linalg.splu(K.tocsc())
    del K
    rows=[]
    for ix,bc in enumerate(cases(n)[0]):
        f=np.zeros(len(xy));f[i]=beta*bc;ref=P@lu.solve(f)
        if ix==0:np.testing.assert_allclose(ref,p0)
        u,it,update,eq=noem_solve(net,G,z,bc,j,h)
        gm,v=net.decode(z,u[h],c,pts)
        np.testing.assert_array_equal(mask,gm)
        v[~gm]=W@u
        rows.append(dict(holes=n*n,sample=ix,model=tag,iterations=it,update=update,converged=int(update<.001),free_force_norm=eq,all_pct=100*rel(v,ref)))
        if ix==0 and n==10 and tag=='hc':
            np.savez_compressed(systems/'heat_100_hc.npz',grid=v,points=pts,outer_T=u,update=update,mask=gm)
    save(tables/f'{name}_{tag}.csv',rows)
    print(tag,name,np.mean([r['all_pct'] for r in rows]),sum(r['converged'] for r in rows),flush=True)
if __name__=='__main__':
    tag=sys.argv[1]
    assert tag in ('hc','plain','released','plain_proj','released_proj')
    cls=Projected if tag.endswith('_proj') else Frozen
    model=Hard() if tag=='hc' else cls(load() if tag.startswith('plain') else getnet())
    for arg in sys.argv[2:]:
        if arg=='panels':panels(model,tag)
        else:sweep(model,tag,int(arg))

