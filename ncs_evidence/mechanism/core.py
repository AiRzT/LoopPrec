"""CPU operators and frozen correction directions for the 24 held-out grids.
All matrix products are independent of the direct solution. No files written here.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import ast, sys, csv, json, time
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
from realistic_3d.realistic_mpm_3d import RealisticFlume3DConfig, StretchedMPMGeometry3D
from realistic_3d.realistic_models_3d import RealisticLoopedMPM3D, unpack_complex_4_roller
from realistic_3d.realistic_time_mpm_3d import BatchedRealisticMPM3D
from looped_mpm.models_3d import pack_complex_4
from looped_mpm.models import DISP_SCALE
from ncs_neuron.double_check import _product
IDS = [str(2026121200+i) for i in range(24)]
FREE = ("u_free","v_free","w_free","flu_free")
SH = (4,20,12,40)
CP = ROOT/"realistic_3d/results/realistic_3d_checkpoints.pt"
HC = ROOT/"hints_comparison"
norm = np.linalg.norm

def dump(name, rows):
    with (OUT/name).open("w", encoding="utf8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def raw(name):
    with np.load(ROOT/"ncs_validation/holdout/raw"/(name+".npz")) as a:
        return dict(log10k=a["field"],log10k_grid=tuple(a[k] for k in ("x","y","z","field")),
                    **{k:a[k].item() for k in a.files if a[k].ndim==0})

def batch(case, info):
    data={}
    for k in (*FREE,"active_node","nodal_vol","vol_mp","kr_mp","pen_conn","pen_N","pen_w",
              "mp_num","me_num","kx","ky"):
        z=np.asarray(info[k] if k in info else case[k])
        a=torch.as_tensor(z, dtype=dict(b=torch.bool,f=torch.float32,i=torch.long)[z.dtype.kind])
        data[k]=a.view(1,*SH[1:]) if a.shape==(9600,) else a.unsqueeze(0)
    return data

def assemble(g,info):
    """Sum the eight quadrature points per cell before global assembly."""
    n=g.n_nodes
    conn=g.conn.reshape(-1,8,8)
    assert np.all(conn==conn[:,:1,:])
    rows=np.repeat(conn[:,0,:],8,axis=1).ravel().astype(np.int32)
    cols=np.tile(conn[:,0,:],(1,8)).ravel().astype(np.int32)
    def mat(v):
        a=sp.csr_matrix((v.ravel(),(rows,cols)),shape=(n,n))
        a.eliminate_zeros()
        return a
    def local(a,b,w):
        return a.transpose(0,2,1) @ (w[:,:,None]*b)
    N,gx,gy,gz=[a.reshape(-1,8,8) for a in [g.N,g.dN_dx,g.dN_dy,g.dN_dz]]
    w=info["vol_mp"].reshape(-1,8)
    G=[gx,gy,gz]
    lam=g.cfg.lam_star
    M=local(N,N,w)
    L=sum(local(d,d,w*info["kr_mp"].reshape(-1,8)) for d in G)
    C=mat(L+1j*info["mp_num"]*M)
    p=info["pen_conn"]
    ps=info["pen_N"]
    pen=sp.csr_matrix(((ps[:,:,None]*ps[:,None,:]*info["pen_w"][:,None,None]).ravel(),
          (np.repeat(p,8,axis=1).ravel(),np.tile(p,(1,8)).ravel())),shape=(n,n))
    K0=sum(local(d,d,w) for d in G)
    blocks=[[None]*4 for j in range(4)]
    for i in range(3):
        blocks[i][i]=mat(K0+(lam+1)*local(G[i],G[i],w))+pen
        for j in range(i+1,3):
            z=local(G[i],G[j],w)
            blocks[i][j]=mat(lam*z+z.transpose(0,2,1))
            blocks[j][i]=blocks[i][j].T
        B=mat(local(N,G[i],w))
        blocks[i][3]=-B.T
        blocks[3][i]=1j*info["me_num"]*B
    blocks[3][3]=C
    return sp.bmat(blocks,format="csr",dtype=np.complex128)

class Models:
    def __init__(self, with_don=False):
        self.g=StretchedMPMGeometry3D(RealisticFlume3DConfig())
        self.m=BatchedRealisticMPM3D(self.g,torch.device("cpu"))
        self.loop=RealisticLoopedMPM3D(base=16)
        self.loop.load_state_dict(torch.load(CP,map_location="cpu",weights_only=True)["looped_f"])
        self.loop.eval().requires_grad_(False)
        self.dons={}
        if with_don:
            # Only import the model definition, never the GPU experiment driver.
            src=HC/"don.py"
            obj=ast.parse(src.read_text(encoding="utf8"))
            obj.body=[h for h in obj.body if isinstance(h,ast.ClassDef) and h.name=="BiotDON"]
            assert len(obj.body)==1
            scope=dict(nn=nn,np=np,torch=torch)
            exec(compile(obj,str(src),"exec"),scope)
            axes=[torch.tensor(2*(v-v[0])/(v[-1]-v[0])-1,dtype=torch.float32)
                  for v in [self.g.z_nodes_1d,self.g.y_nodes_1d,self.g.x_nodes_1d]]
            coords=torch.stack(torch.meshgrid(*axes,indexing="ij"),dim=-1).reshape(-1,3)
            for name,path in [("don","biot_don.pt"),("same","matched/skipdon.pt")]:
                d=torch.load(HC/path,map_location="cpu",weights_only=True)
                skip=d.get("jacobi_skip",0.)
                net=scope["BiotDON"]()
                net.load_state_dict({k.removeprefix("core."):v for k,v in d.items() if k!="jacobi_skip"})
                net.eval().requires_grad_(False)
                self.dons[name]=(net,skip,net.basis(coords))

class Problem:
    def __init__(self, models, name):
        self.name=name
        i=IDS.index(name)
        self.group="ID" if i<12 else "OOD"
        self.donor=IDS[(i//12)*12+(i+1)%12]
        self.g=g=models.g
        self.case=c=raw(name)
        self.info=info=g.case_masks_and_params(c)
        self.free=np.stack([info[k] for k in FREE]).ravel()
        self.idx=np.flatnonzero(self.free)
        self.nu=int(self.free[:3*g.n_nodes].sum())
        self.base=dict(case=name,group=self.group,donor=self.donor,nfree=len(self.idx))
        self.b=b=batch(c,info)
        self.gates=gates=models.loop
        pre=models.m.precompute_batch(b)
        self.mag=torch.stack([pre[k] for k in ("du","dv","dw","dp")])
        self.good=gates.encode_material(pre["static_feats"])
        other=raw(self.donor)
        wrong={**c, **{k:other[k] for k in ("log10k","log10k_grid")}}
        badpre=models.m.precompute_batch(batch(wrong,g.case_masks_and_params(wrong)))
        diff=(badpre["static_feats"]-pre["static_feats"]).abs().amax(dim=(0,2,3,4))
        assert set(torch.nonzero(diff).flatten().tolist()) <= {0,8,9,12} and diff[0]>0
        self.bad=gates.encode_material(badpre["static_feats"])
        self.dons={k:(net,skip,T,net.material(pre["static_feats"])) for k,(net,skip,T) in models.dons.items()}
        A=assemble(g,info)
        u=np.zeros((4,g.n_nodes),np.complex128)
        u[3]=info["q_dirichlet"]
        self.prescribed=u.ravel().copy()
        ext=np.zeros_like(u)
        ext[2]=info["fw_top"]
        self.f=(ext.ravel()-A@u.ravel())[self.idx]
        self.A=A[self.idx,:][:,self.idx].tocsr()
        self.dc=self.A.diagonal()
        self.diag=self.mag.flatten().numpy()[self.idx].astype(float)
        np.testing.assert_allclose(self.diag,abs(self.dc),rtol=1e-5)
        self.W=self.paired_norm(self.f)
        self.x0=np.zeros_like(self.f)
        u[3]=info["q_col"]
        self.x0[:]=u.ravel()[self.idx]
        self.mulerr=self.check_matrix()
        with np.load(ROOT/"ablation_4/biot/refs"/(name+".npz")) as f:
            self.ref=f["x"].ravel()[self.idx].astype(np.complex128)
        self.E=self.paired_norm(self.ref)
        self.refres=self.rel(self.f-self.A@self.ref,self.W)
        assert max(self.refres)<3e-4, self.refres

    def check_matrix(self):
        rng=np.random.default_rng(785)
        t=rng.standard_normal(len(self.idx))+1j*rng.standard_normal(len(self.idx))
        z=np.zeros_like(self.prescribed)
        z[self.idx]=t
        y=_product(self.g,self.info,z.reshape(4,-1)).ravel()[self.idx]
        err=max(self.rel(self.A@t-y,self.paired_norm(y)))
        assert err<1e-12
        return err

    def true_residual(self,x):
        z=self.prescribed.copy()
        z[self.idx]=x
        a=_product(self.g,self.info,z.reshape(4,-1))
        a[2]-=self.info["fw_top"]
        return self.rel(a.ravel()[self.idx],self.W)

    def paired_norm(self,v):
        u,q=norm(v[:self.nu]),norm(v[self.nu:])
        return np.where(np.arange(len(v))<self.nu,u,q)

    def rel(self,v,s):
        return (norm(v[:self.nu])/s[0],norm(v[self.nu:])/s[-1])

    def correct(self,r,kind):
        if kind=="jac":return r/self.dc
        if kind=="skip":return float(self.gates.jacobi_skip)*r/self.diag
        full=np.zeros(38400,dtype=np.complex64)
        full[self.idx]=r
        rs=torch.from_numpy(full.reshape(4,1,*SH[1:]))
        a=pack_complex_4(*(rs/self.mag))
        size=a.square().mean().sqrt().clamp_min(1e-20)
        a=a/size
        loop=self.gates
        if kind in self.dons:
            net,skip,T,gate=self.dons[kind]
            y=skip*a+net(a,gate,T)
        elif kind in ("no_cross","no_q_to_u","no_u_to_q"):
            # Split the input, freeze all gates and keep the two diagonal output blocks.
            u=a.clone()
            u[:,6:]=0
            q=a.clone()
            q[:,:6]=0
            f=loop.apply_vcycle(u,self.good)
            h=loop.apply_vcycle(q,self.good)
            y=torch.cat([f[:,:6],h[:,6:]],1)
            if kind=="no_q_to_u":y[:,6:]+=f[:,6:]
            if kind=="no_u_to_q":y[:,:6]+=h[:,:6]
        elif kind=="no_deep":
            g1,g2,_,_,d2,d1=self.good
            z1=loop.e1(a,*g1)
            z2=loop.e2(F.avg_pool3d(z1,2),*g2)
            z2=loop.d2(torch.cat([z2.new_zeros(1,48,*z2.shape[-3:]),z2],1),*d2)
            z1=loop.d1(torch.cat([F.interpolate(z2,size=z1.shape[-3:],mode="trilinear",align_corners=False),z1],1),*d1)
            y=loop.jacobi_skip*a+loop.head(z1)
        elif kind in ("full","wrong_k","head"):
            y=loop.apply_vcycle(a,self.bad if kind=="wrong_k" else self.good)
            if kind=="head":y=y-loop.jacobi_skip*a
        else:raise KeyError(kind)
        z=torch.stack(unpack_complex_4_roller(size*y,self.b)).flatten().numpy()
        assert np.count_nonzero(z[~self.free])==0
        return z[self.idx].astype(np.complex128)
