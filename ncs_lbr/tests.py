"""Reproduce algebraic, transfer, operator and acceptance checks on the GPU host."""
from pathlib import Path
import argparse
import numpy as np
import torch
from pilot import test, ex
from recovery import minimax, acceptable, block_gram
from strict import save, validate
from precision import compression_test


def test_minimax():
    rng=np.random.default_rng(40271)
    results=[]
    for rank in (1,2,3):
        for level in (0,1e-7,.4,1.,50.):
            X=rng.standard_normal((2,29,rank+1))+1j*rng.standard_normal((2,29,rank+1))
            if rank>1 and level==1:
                X[:,:,0]=X[:,:,1]*(1.+1e-10)
            X[1,:,-1]*=level
            ref=X.conj().transpose(0,2,1)@X
            vectors=[torch.tensor(X[:,:,j],device='cuda') for j in range(rank+1)]
            # Two logical rows distributed over three displacement components and one pressure.
            fields=[torch.stack((v[0],torch.zeros_like(v[0]),torch.zeros_like(v[0]),v[1])) for v in vectors]
            g=block_gram(fields)
            np.testing.assert_allclose(ref,g,rtol=3e-13,atol=5e-13)
            n=np.linalg.norm(X[:,:,-1],axis=1)
            tol=.01
            c,stats=minimax(g,n,tol)
            err=np.linalg.norm(X[:,:,-1]-X[:,:,:-1]@c,axis=1)
            primal=(err/np.maximum(n,tol))**2
            penalty=1.e-6*np.vdot(c,c).real/np.dot(n,n)
            np.testing.assert_allclose(max(primal)+penalty,stats['obj'],rtol=1e-11)
            assert stats['gap']<1e-7 and stats['obj']<=1.+1e-10
            results.append(dict(rank=rank,ratio=level,**stats))
    assert not acceptable([1.,1.],[1.,0.],.01)
    assert not acceptable([1.,1.],[.1,float('inf')],.01)
    return results


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    out=p.parse_args().output
    if out.exists():
        raise FileExistsError(out)
    model=ex.configure()
    results=dict(minimax=test_minimax(),pilot=test(model))
    for i in (-1,-2):
        case=ex.bench.sample(i)[0]
        results[str(i)]=dict(operator=validate(case,ex.sc),packing=compression_test(model,case))
    save(out,results)
    print('tests passed',flush=True)

if __name__=='__main__':
    main()

