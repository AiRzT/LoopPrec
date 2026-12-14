"""Neural residual smoothing + scalar Looped / LBR on new exact-Dirichlet systems."""
import os,sys,csv,time,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import scipy.sparse as sp
import numpy as np
from scipy.sparse.linalg import splu
from numba import njit
root=Path(__file__).resolve().parent
base=root.parent/'ncs_paper_compare/noem'
sys.path.insert(0,str(base))
from scalar import Hierarchy,solve,aggregates
import darcy_bench as db
from threadpoolctl import threadpool_limits
out=root/'loop'
theta=np.load(out/'shared.npz')
par=[np.ascontiguousarray(theta[k]) for k in ('skip','W','v')]
norm=np.linalg.norm
now=time.perf_counter
@njit
def mlp(u,w,q,s,skip,W,v):
    y=skip[0]*u+skip[1]*w+skip[2]*q
    rms=max(1.e-20,np.sqrt(np.dot(u,u)/len(u)))
    for i in range(len(u)):
        val=0.
        for j in range(len(v)):
            a=(u[i]*W[0,j]+w[i]*W[1,j]+q[i]*W[2,j])/rms
            val+=v[j]*np.tanh(a)
        y[i]+=rms*val
    return y*s
def neural(self,r):
    s=self.rs
    z=s*r
    w=s*(self.A@(s*z))
    q=s*(self.A@(s*w))
    return mlp(z,w,q,s,*par)
def build(A,method):
    pc=Hierarchy(A,None)
    if method in ('loop','loop_lbr'):
        lev=pc
        while not hasattr(lev,'direct'):
            lev.rs=np.sqrt(lev.scale)
            lev.filt=neural.__get__(lev)
            lev=lev.child
    return pc
def run(A,b,mask,method):
    tic=now()
    if method=='lu':
        lu=splu(A.tocsc())
        mid=now();z=lu.solve(b)
        return z,now()-tic,mid-tic,1,0,0
    pc=build(A,method);mid=now()
    z,stat=solve(pc,b,mask,use=method=='loop_lbr',tol=1.e-8,restart=4)
    return z,now()-tic,mid-tic,stat['iters'],stat['attempts'],stat['accepted']
def run_case(tag):
    nonlinear=tag=='6e'
    if tag=='7':
        h=.01;a=-1/h+h/6
        A=sp.diags([a,2/h+2*h/3,a],[-1,0,1],shape=(999,999),format='csr')
        t=(np.arange(1,1000)*h)%1.
        b=h*t*(1.-t);b[[0,-1]]-=.15*a
        ref=sp.linalg.spsolve(A,b)
        mask=(t>=.25)&(t<.75)
        pub=np.load(root/'supp/fig7_pde.npz')
        def field(z):return np.r_[.15,z,.15]
        noem=pub['seg10'][0]
    else:
        if tag=='3':path=base/'one_outputs';stem='one'
        elif tag.startswith('6'):path=root/'darcy/systems';stem=tag[1:]
        else:path=root/'heat/systems';stem=tag
        A=sp.load_npz(path/(stem+'_A.npz'))
        if tag.startswith('6'):
            d=dict(np.load(path/(stem+'.npz')))
            mask=np.isin(d['free'],d['core'])
            b=d['b'];ref=d['x']
            def field(z):
                f=d['boundary'].copy();f[d['free']]=z
                return f
            if nonlinear:
                Ae,be=db.picard_step(ref,d['boundary'])
                assert norm(Ae@ref-be)/norm(be)<1.e-9
            noem=None
        else:
            d=dict(np.load(path/(stem+'_fields.npz')))
            mask=d['mask'];b=d['b'];ref=d['ref']
            if tag=='3':
                def field(z):return np.r_[0.,z,0.]
                noem=field(d['noem'])
            else:
                P=sp.load_npz(path/(stem+'_P.npz'))
                def field(z):
                    f=np.empty(len(d['xy']));f[d['free']]=z;f[d['fixed']]=d['bc']
                    return P@f
                data=np.load(path/(stem+'_grid.npz'))
                noem=data['noem']
                assert norm(field(ref)-data['reference'])/norm(data['reference'])<1.e-10
    assert norm(A@ref-b)/norm(b)<1.e-9
    def err(y):return 100*norm(y-field(ref))/norm(field(ref))
    opts=['lu','jacobi','loop','loop_lbr']
    rows=[];ans={}
    for rep in range(3):
        for method in opts[rep:]+opts[:rep]:
            dur=setup=its=tries=accept=0
            x=None
            for outer in range(100):
                if nonlinear:
                    start=now()
                    A,b=db.picard_step(x,d['boundary'])
                    dur+=now()-start
                z,total,prep,k,a,c=run(A,b,mask,method)
                dur+=total;setup+=prep;its+=k;tries+=a;accept+=c
                update=1 if x is None else norm(x-z)/norm(z)
                x=z
                if not nonlinear or update<1.e-9:break
            if nonlinear:A,b=db.picard_step(x,d['boundary'])
            res=norm(A@x-b)/norm(b)
            if rep==0:ans[method]=x.copy()
            rows.append(dict(case=tag,n=len(b),method=method,repeat=rep,outer=outer+1,inner=its,attempted=tries,accepted=accept,setup_s=setup,total_s=dur,residual=res,passed=int(res<1.01e-8),field_pct=err(field(x)),public_net_pct='' if noem is None else err(noem)))
            print(tag,rep,method,len(b),its,res,round(dur,5),flush=True)
    np.savez_compressed(out/(tag+'.npz'),**ans,ref=ref,mask=mask)
    with (out/(tag+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for test,result in zip(theta['test'].astype(float),theta['output']):
            pred=mlp(*np.ascontiguousarray(test.T),np.ones(len(test)),*par)
            np.testing.assert_allclose(pred,result,atol=2.e-6)
        aggregates(np.array([0,1],np.int32),np.array([0],np.int32),np.array([1.]))
        for tag in sys.argv[1:] or ['6b','6e','heat_100']:
            run_case(tag)

