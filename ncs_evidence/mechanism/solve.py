"""CPU FGMRES(160) with identical Jacobi-network-Jacobi wrapper on held-out inputs."""
from core import *
TAU=0.003
CAP=480
METHODS=("full","no_cross","wrong_k","no_deep","head","skip","jac","jac_damped")

def solve(p,key):
    x=p.x0.copy()
    b=(p.f-p.A@x)/p.W
    count=0
    checks=0
    hist=[]
    done=False
    while count<CAP and not done:
        steps=min(CAP-count,160)
        V=np.empty((steps+1,len(x)),np.complex128)
        Z=np.empty((steps,len(x)),np.complex128)
        H=np.zeros((steps+1,steps),np.complex128)
        beta=norm(b)
        V[0]=b/beta
        for j in range(steps):
            r=V[j]*p.W
            z=.4*(r/p.dc)
            left=r-p.A@z
            z+=.4*left/p.dc if key=="jac_damped" else p.correct(left,key)
            z+=.4*((r-p.A@z)/p.dc)
            Z[j]=z
            q=(p.A@z)/p.W
            v=V[:j+1]
            for _ in range(2):
                h=(v@q.conj()).conj()
                H[:j+1,j]+=h
                q-=v.T@h
            H[j+1,j]=norm(q)
            assert H[j+1,j].real>1.e-20
            V[j+1]=q/H[j+1,j].real
            l=j+1
            count+=1
            if l%4 and l!=steps:continue
            e=np.zeros(l+1,np.complex128)
            e[0]=beta
            hs=H[:l+1,:l]
            y=np.linalg.lstsq(hs,e,rcond=1.e-13)[0]
            est=norm(e-hs@y)
            if l!=steps and est>1.42*TAU:continue
            trial=x+Z[:l].T@y
            res=p.f-p.A@trial
            checks+=1
            ru,rq=p.rel(res,p.W)
            done=max(ru,rq)<=TAU
            hist.append([count,est,ru,rq])
            if done or l==steps:
                x,b=trial,res/p.W
                break
    # Reintegrate in physical space separately after stopping.
    u,q=p.true_residual(x)
    assert max(abs(u-ru),abs(q-rq))<2e-10
    assert (max(u,q)<=TAU)==done
    eu,eq=p.rel(x-p.ref,p.E)
    return dict(**p.base,method=key,steps=count,passed=bool(done),
                fine_mv=3*count+1+checks,model_calls=count*(2 if key=="no_cross"
                    else 0 if key in ("skip","jac","jac_damped") else 1),
                ru=ru,rq=rq,independent_ru=u,independent_rq=q,
                u_err_pct=eu*100,q_err_pct=eq*100,trace=json.dumps(hist))

@torch.inference_mode()
def main():
    m=Models()
    results=[]
    t=time.perf_counter()
    for i in [j for z in zip(range(12),range(12,24)) for j in z]:
        p=Problem(m,IDS[i])
        for name in METHODS:
            row=solve(p,name)
            results.append(row)
            print(p.name,name,row["steps"],row["passed"],round(time.perf_counter()-t,2),flush=True)
        dump("fgmres.csv",results)
        del p

if __name__=="__main__":
    main()
