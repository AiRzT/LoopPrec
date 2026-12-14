"""Yang et al. 2023, Table 1 series 1. No pressure measurements enter this module."""
from pathlib import Path
import csv
import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from realistic_3d.realistic_mpm_3d import (RealisticFlume3DConfig,
    StretchedMPMGeometry3D, eval_field_on_points_3d)

# Measured wavelength L, metres. Rows T=1.0:0.2:2.6, columns nominal U=-0.2:0.1:0.2.
# Source https://doi.org/10.1029/2022JC019158 Table 1, tests 1-45.
L = np.array([[1.23,1.40,1.54,1.71,1.86],[1.71,1.94,2.16,2.31,2.47],
              [2.28,2.50,2.67,2.89,3.08],[2.84,3.02,3.28,3.48,3.66],
              [3.40,3.56,3.77,4.00,4.16],[3.90,4.10,4.30,4.60,4.79],
              [4.40,4.68,4.89,5.12,5.37],[4.92,5.22,5.45,5.63,5.85],
              [5.45,5.56,5.78,6.05,6.30]])
PERIOD = np.arange(10,27,2)/10
U = np.arange(-2,3)/10
DEPTH = np.array([.06,.09,.15])
KH = 9.6e-5
GAMMA = 9810.
WATER = .6
POROSITY = .40
SAT = .992
STORAGE = POROSITY * (1/2.2e9+(1-SAT)/(101325+GAMMA*WATER))
GAUGE = POROSITY * (1/2.2e9+(1-SAT)/(GAMMA*WATER))


def write(name,rows):
    with (HERE/name).open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class Box(StretchedMPMGeometry3D):
    """Original grid and top quadrature. No void or pipe penalty."""
    def build_pipe_surface_penalty(self,*args,**kw):
        return np.zeros((0,8),int),np.zeros((0,8)),np.zeros(0)


def geometry(nx,nz,ny=2,storage=STORAGE):
    return Box(RealisticFlume3DConfig(lx=4.,ly=1.,hs=.6,water_depth=WATER,
         nx_node=nx,ny_node=ny,nz_node=nz,alpha_x=1e-6,alpha_z=1.45,
         shear_modulus=1e7,poisson=.30,gamma_w=GAMMA,storage=storage,pipe_radius=0.,
         n_sub=2))


def case(g,i,j):
    k = 2*np.pi/L[i,j]
    return dict(name=f"Yang_{5*i+j+1:02d}",period=float(PERIOD[i]),kw=k,kx=k,ky=0.,
                has_pipe=False,xc=0.,zc=-2.,
                log10k=np.full((g.nz_c,g.ny_c,g.nx_c),np.log10(KH)))


def sense(g,q,offset=0.):
    return eval_field_on_points_3d(g,q,np.full(3,offset),np.zeros(3),g.cfg.hs-DEPTH)


class Section:
    """Project the 3D MPM basis on y-invariant fields. v=0 by symmetry."""
    def __init__(self,nx,nz,storage=STORAGE):
        g = self.g = geometry(nx,nz,storage=storage)
        n = nx*nz
        idx = np.broadcast_to(np.arange(n).reshape(nz,1,nx),(nz,g.ny_n,nx)).ravel()
        self.R = sp.csr_matrix((np.ones(g.n_nodes),(np.arange(g.n_nodes),idx)),
                               shape=(g.n_nodes,n))
        def basis(X):
            return sp.csr_matrix((X.ravel(),idx[g.conn].ravel(),np.arange(g.n_mp+1)*8),
                                 shape=(g.n_mp,n))
        N,dx,dz = map(basis,(g.N,g.dN_dx,g.dN_dz))
        V = sp.diags(g.mp_vol_full)
        X,Z,XZ = dx.T@V@dx, dz.T@V@dz, dx.T@V@dz
        lam = g.cfg.lam_star
        self.K = sp.bmat([[(lam+2)*X+Z, lam*XZ+XZ.T],
                          [lam*XZ.T+XZ, X+(lam+2)*Z]],format="csr")
        self.D = N.T@V@sp.hstack([dx,dz])
        self.C,self.M = X+Z,N.T@V@N
        self.free = np.concatenate([a.reshape(nz,g.ny_n,nx)[:,0,:].ravel()
            for a in (~(g.is_side_x|g.is_bottom),~g.is_bottom,~g.is_top)])
        self.n = n

    def solve(self,i):
        g,n = self.g,self.n
        k = 2*np.pi/L[i]
        omega = 2*np.pi/PERIOD[i]
        coeff = 1j*omega*GAMMA/KH
        A = sp.bmat([[self.K,-self.D.T],
                     [coeff/g.cfg.shear_modulus*self.D,self.C+coeff*g.cfg.storage*self.M]],
                    format="csr")
        x = np.zeros((3*n,len(U)),complex)
        x[-g.nx_n:] = np.exp(-1j*np.outer(g.x_nodes_1d,k))
        fw = np.zeros((g.n_nodes,len(U)),complex)
        wave = np.exp(-1j*np.outer(g.top_face_x,k))
        np.add.at(fw,g.top_face_nodes,-(g.top_face_w[:,None,None]*g.top_face_N[:,:,None]*
                                        wave[:,None,:]))
        rhs = -A@x
        rhs[n:2*n] += self.R.T @ fw
        Af = A[self.free][:,self.free].tocsc()
        b = rhs[self.free]
        x[self.free] = splu(Af).solve(b)
        err = np.linalg.norm(Af@x[self.free]-b,axis=0)/np.linalg.norm(b,axis=0)
        assert err.max() < 1e-9
        return x.reshape(3,g.nz_n,g.nx_n,len(U)),err


def simulate():
    rows = []
    for label,nx,nz,s in (("coarse",33,17,STORAGE),("middle",65,33,STORAGE),
                           ("fine",129,65,STORAGE),("gauge",65,33,GAUGE)):
        model = Section(nx,nz,s)
        g = model.g
        for i,T in enumerate(PERIOD):
            fields,res = model.solve(i)
            for offset in ([0.,-.25,.25] if label=="middle" else [0.]):
                for j,u in enumerate(U):
                    q = np.repeat(fields[2,:,None,:,j],g.ny_n,axis=1)
                    H = sense(g,q,offset)
                    for d,h in zip(DEPTH,H):
                        rows.append(dict(test=5*i+j+1,T_s=T,U_m_s=u,L_m=L[i,j],
                            k_rad_m=2*np.pi/L[i,j],scenario=label,nx=nx,nz=nz,
                            storage_Pa_inv=s,x_m=offset,depth_cm=round(100*d),
                            transfer_re=h.real,transfer_im=h.imag,residual=res[j]))
        print(label, "done",flush=True)
    write("transfer.csv",rows)


if __name__=="__main__":
    simulate()
