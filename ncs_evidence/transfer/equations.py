"""Small independent 3-D Q1 finite-element test problems. SI-free nondimensional data.

No call to a Biot/MPM operator, no imported matrix or reference field.
All element matrices are integrated at 2 x 2 x 2 Gauss points.
"""
from itertools import product
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from numpy.linalg import norm

PHYSICS=('elasticity','darcy','thermoelasticity')
MATERIALS=('smooth','layers','inclusion')
LOADS=('axial','oblique')
GRID=(12,8,8)  # Nx, Ny, Nz
NU=.29
DT=.025
TABS=1.

def relative(x,y):
    return norm(x-y)/norm(y)

class Q1:
    def __init__(self,dims=GRID):
        nx,ny,nz=dims
        self.shape=(nz,ny,nx)
        self.n=nx*ny*nz
        z,y,x=np.meshgrid(np.linspace(0.,1.,nz),np.linspace(0.,1.,ny),
                          np.linspace(0.,1.,nx),indexing='ij')
        self.xyz=np.array([x.ravel(),y.ravel(),z.ravel()])
        self.fixed=(x.ravel()==0.)
        self.end=(x.ravel()==1.)
        verts=np.arange(self.n).reshape(self.shape)
        start=verts[:-1,:-1,:-1].ravel()
        corners=np.array(list(product([0,1],repeat=3)))
        self.cells=start[:,None]+(corners@np.array([1,nx,nx*ny]))[None,:]
        self.centers=self.xyz[:,self.cells].mean(axis=-1)
        self.h=1./(np.asarray(dims)-1.)
        self._elements(corners)

    def _elements(self,corners):
        S=2.*corners-1.
        h=self.h
        self.K=np.zeros((8,8))
        self.M=np.zeros((8,8))
        self.B=np.zeros((8,24))
        self.H=np.zeros((24,24))
        mu=1./(2*(1+NU))
        lam=NU/((1+NU)*(1-2*NU))
        for p in S/np.sqrt(3.):
            v=(1.+S*p)/2.
            N=v.prod(axis=1)
            G=np.array([S[:,d]/h[d]*v[:,(d+1)%3]*v[:,(d+2)%3] for d in range(3)])
            w=h.prod()/8.
            self.M+=w*np.outer(N,N)
            self.K+=w*G.T@G
            self.B+=w*np.outer(N,G.ravel())
            # Pure elasticity. Blocks (a,b): mu I grad N_i.grad N_j
            # + lambda N_i,a N_j,b + mu N_i,b N_j,a.
            for a in range(3):
                for b in range(3):
                    self.H[a*8:a*8+8,b*8:b*8+8]+=w*(
                        mu*(a==b)*(G.T@G)+lam*np.outer(G[a],G[b])+mu*np.outer(G[b],G[a]))

    def assemble(self,op,coeff):
        m,n=op.shape[0]//8,op.shape[1]//8
        I=np.concatenate([self.cells+i*self.n for i in range(m)],axis=1)
        J=np.concatenate([self.cells+j*self.n for j in range(n)],axis=1)
        vals=coeff[:,None,None]*op
        A=sp.coo_matrix((vals.ravel(),(np.repeat(I,n*8,axis=1).ravel(),
                        np.tile(J,(1,m*8)).ravel())),shape=(m*self.n,n*self.n)).tocsr()
        A.eliminate_zeros()
        return A

    def nodal(self,elem):
        return np.bincount(self.cells.ravel(),weights=np.repeat(elem,8))/np.bincount(self.cells.ravel())

    def traction(self,which):
        # Consistent Q1 integration on x=1. Bilinear terms integrated exactly.
        nx=self.shape[2]
        cells=self.cells[self.end[self.cells[:,-1]]]
        ids=cells[:,4:]
        y,z=self.xyz[1:,ids]
        if which=='axial':
            f=np.stack([np.ones_like(y),0*y,0*y])
        elif which=='oblique':
            f=np.stack([.23*(2*y-1),.55*(1-z),-.65*(1.+.3*(y-.5))])
        else:
            f=np.stack([.6+y*.4,.4*z,-.2*y])
        a=np.array([[2.,1.],[1.,2.]])/6.
        M=np.kron(a,a)*self.h[1:].prod()
        return np.concatenate([np.bincount(ids.ravel(),weights=(v@M).ravel(),minlength=self.n)
                               for v in f])

    def patch(self):
        ones=np.ones(len(self.cells))
        x,y,z=self.xyz
        H=self.assemble(self.H,ones)
        K=self.assemble(self.K,ones)
        B=self.assemble(self.B,ones)
        M=self.assemble(self.M,ones)
        right=self.traction('axial')
        both=right.copy()
        both[:self.n][self.fixed]=-right[:self.n][self.end]
        err=dict(uniaxial=relative(H@np.r_[x,-NU*y,-NU*z],both),
                 unit_flux=relative(K@x,both[:self.n]),
                 dilation=relative(B@np.r_[x,y,z],3*M@np.ones(self.n)),
                 volume=abs(M.sum()-1.),gradient_partition=norm(K@np.ones(self.n)))
        assert max(err.values())<1e-11,err
        return err

def coefficients(m,tag):
    x,y,z=m.centers
    if tag=='smooth':
        a=.5+.45*np.cos(2*np.pi*x)*np.sin(np.pi*y)*np.cos(2*np.pi*z)
        E=1.+2.*a
        k=1.+4.*a
    elif tag=='layers':
        a=(z>.33+.17*x-.06*y).astype(float)
        E=1.+11.*a
        k=1.-.98*a
    elif tag=='inclusion':
        a=(((x-.55)/.27)**2+((y-.42)/.32)**2+((z-.56)/.29)**2<1.).astype(float)
        E=1.+39.*a
        k=1.+99.*a
    elif tag=='calibration':
        a=(x+y+z)/3.
        E=1.+7.*a
        k=1./(1.+9.*a)
    else: raise ValueError(tag)
    return E,k,.4+.25*a,1.+.3*a


class System:
    def __init__(self,m,kind,mat):
        self.m,self.kind,self.mat=m,kind,mat
        self.mechanical=kind!='darcy'
        self.scalar=kind!='elasticity'
        self.E,self.k,self.beta,self.c=coefficients(m,mat)
        self.u=np.flatnonzero(np.tile(~m.fixed,3)) if self.mechanical else np.empty(0,int)
        self.s=np.flatnonzero(~(m.fixed|m.end)) if self.scalar else np.empty(0,int)
        self.index=np.r_[self.u,3*m.n+self.s]
        self.n_u=len(self.u)
        self.n_s=len(self.s)
        self.blocks=[sl for sl,n in ((slice(0,self.n_u),self.n_u),(slice(self.n_u,None),self.n_s)) if n]
        if self.mechanical:
            K=m.assemble(m.H,self.E)
            self.K=K[self.u][:,self.u].tocsr()
        if self.scalar:
            self.T=m.assemble(m.K,self.k)
            if kind=='thermoelasticity':
                # c dT/dt - div(k grad T) + T_abs beta div(du/dt) = 0
                # The row is multiplied by dt. Initial displacement and temperature change are zero.
                self.T=DT*self.T+m.assemble(m.M,self.c)
                self.B=m.assemble(m.B,self.beta)[:,self.u].tocsr()
            self.L=self.T[self.s][:,self.s].tocsr()
        if kind=='thermoelasticity':
            B=self.B[self.s]
            self.A=sp.bmat([[self.K,-B.T],[TABS*B,self.L]],format='csr')
        elif self.mechanical: self.A=self.K
        else: self.A=self.L
        self.diag=self.A.diagonal()
        assert self.diag.min()>0.
        self.A.sort_indices()
        self.rigid=self.rigid_modes() if self.mechanical else None

    def rigid_modes(self):
        x,y,z=self.m.xyz-.5
        a=np.ones_like(x)
        o=np.zeros_like(x)
        return np.stack([np.r_[a,o,o],np.r_[o,a,o],np.r_[o,o,a],np.r_[o,-z,y],
                         np.r_[z,o,-x],np.r_[-y,x,o]],axis=1)[self.u]

    def rhs(self,load):
        m=self.m
        x,y,z=m.xyz
        scale=.2 if self.kind=='thermoelasticity' else 1.
        if self.mechanical:
            f=m.traction(load)[self.u]*scale
        if self.scalar:
            prescribed=1.+0.*x if load=='axial' else (
                .4+.60*y+.3*z+.2*y*z if load=='oblique' else 1.+.3*y-.2*z)
            fixed=prescribed*m.end
            g=-(self.T@fixed)[self.s]
            if self.kind=='thermoelasticity':
                f=f+self.B.T@fixed
                return np.r_[f,g]
            return g
        return f

    def scales(self,b):
        w=np.zeros_like(b)
        for sl in self.blocks: w[sl]=norm(b[sl])
        assert w.min()>0
        return w

    def errors(self,x,ref):
        return {name:100*relative(x[sl],ref[sl]) if n else '' for name,sl,n in (
            ('u_pct',slice(0,self.n_u),self.n_u),('scalar_pct',slice(self.n_u,None),self.n_s))}

    def verify_coupling(self,b,ref):
        if self.kind!='thermoelasticity':return {}
        # Remove strain feedback, then compare displacements with the thermal stress term removed.
        f,g=b[:self.n_u],b[self.n_u:]
        y=splu(self.L.tocsc()).solve(g)
        Klu=splu(self.K.tocsc())
        u_no_feedback=Klu.solve(f+self.B[self.s].T@y)
        return dict(feedback_temperature_pct=100*relative(y,ref[self.n_u:]),
                    feedback_displacement_pct=100*relative(u_no_feedback,ref[:self.n_u]),
                    interior_heat_stress_pct=100*relative(Klu.solve(f),ref[:self.n_u]))
