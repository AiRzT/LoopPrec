"""Generate independent GP/FEM operators for a single perforated NOE."""
from pathlib import Path
import sys,os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from sweep import *
from heat_transfer.fem_solver import meshing
seed=20261214
# Match the 64 input positions returned by generate_don_mesh.
xy,tri,edge=meshing.get_mesh(.05,.8,.8,.15,.01)
edge=np.asarray(edge,dtype=int)
with np.load(systems/'heat_1_fields.npz') as d:
    np.testing.assert_allclose(xy[edge],d['outer_nodes'][d['interface'][0]]-.35,atol=1e-8)
free=np.setdiff1d(np.arange(len(xy)),edge)
K=assemble(xy,tri)
T=np.zeros((len(xy),64));T[edge]=np.eye(64)
T[free]=sp.linalg.splu(K[free][:,free].tocsc()).solve(-K[free][:,edge].toarray())
res=np.max(abs((K@T)[free]));assert res<1.e-10
np.testing.assert_allclose(T.sum(1),1.,atol=1.e-10)
D2=((xy[edge,None,:]-xy[None,edge,:])**2).sum(2)
cov=np.exp(-.5*D2/.3**2)
B=np.random.default_rng(seed).standard_normal((6000,64))@np.linalg.cholesky(cov+1.e-11*np.eye(64)).T
B-=B.mean(1,keepdims=True)
L=B@T.T
np.testing.assert_array_equal(L[:,edge],B)
np.savez_compressed(D/'gp_fem.npz',seed=seed,xy=xy,tri=tri,edge=edge,free=free,bc=B,transfer=T)
info=dict(seed=seed,train=5000,val=500,test=500,nodes=len(xy),elements=len(tri),max_basis_residual=res,mean_check=abs(B.mean(1)).max(),length_scale=.3)
print(info)
(D/'gp.json').write_text(json.dumps(info,indent=2))

