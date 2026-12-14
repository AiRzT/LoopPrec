"""Fixed-geometry 20-RHS runs from the authors' ten NPZs. One thread."""
from loopsolve import *
from heat_bench import assemble
target=out/'batch'
target.mkdir(exist_ok=True)
def process(n):
    tag=f'heat_{n*n}'
    S=root/'heat/systems'
    D=dict(np.load(S/(tag+'_fields.npz')))
    A=sp.load_npz(S/(tag+'_A.npz'))
    P=sp.load_npz(S/(tag+'_P.npz'))
    xy,tri,free,fixed,mask=[D[x] for x in ('xy','tri','free','fixed','mask')]
    F=assemble(xy,tri)
    C=-F[free][:,fixed]
    del F
    Z=np.load(base/'upstream/heat_transfer/multi_hole_problem/bc_set'/f'HoleNum_{n}BCs.npz')
    cases=np.hstack([Z[k+'_T_BC_list'] for k in ('left','right')])
    assert np.array_equal(D['bc'],cases[0])
    np.testing.assert_allclose(C@cases[0],D['b'])
    methods=['lu','jacobi','loop','loop_lbr']
    t=now();lu=splu(A.tocsc());lt=now()-t
    t=now();jac=build(A,'jacobi');jt=now()-t
    t=now();pc=build(A,'loop');pt=now()-t
    raw=list(csv.DictReader((root/'heat/tables'/(tag+'.csv')).open()))
    rows=[]
    for i,bc in enumerate(cases):
        tic=now()
        b=C@bc
        rhs=now()-tic
        def grid(x):
            v=np.empty(len(xy));v[fixed]=bc;v[free]=x
            return P@v
        sols={}
        start=i%4
        for method in methods[start:]+methods[:start]:
            tic=now()
            if method=='lu':
                x=lu.solve(b)
                d=dict(iters=1,attempts=0,accepted=0)
                setup=lt
            else:
                x,d=solve(jac if method=='jacobi' else pc,b,mask,use=method=='loop_lbr')
                setup=jt if method=='jacobi' else pt
            mid=now();g=grid(x);end=now()
            res=norm(A@x-b)/norm(b)
            sols[method]=(g,dict(case=tag,sample=i,method=method,n=len(b),iters=d['iters'],accepted=d['accepted'],residual=res,passed=int(res<1.01e-8),setup_s=setup,rhs_s=rhs,solve_s=mid-tic,sample_s=end-mid,online_s=rhs+end-tic))
        ref=sols['lu'][0]
        assert int(raw[i]['sample'])==i
        if i==0:
            gg=np.load(S/(tag+'_grid.npz'))
            assert norm(ref-gg['reference'])/norm(ref)<1.e-10
        for method,(g,d) in sols.items():
            d.update(field_pct=100*norm(g-ref)/norm(ref),noem_penalty_field_pct=raw[i]['all_pct'],noem_solve_decode_s=float(raw[i]['solve_NOEM_s'])+float(raw[i]['decode_all_s']))
            rows.append(d)
        if (i+1)%5==0:
            print(tag,i+1,d,flush=True)
            with (target/(tag+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        mlp(*np.ascontiguousarray(theta['test'][0].astype(float).T),np.ones(64),*par)
        aggregates(np.array([0,1],np.int32),np.array([0],np.int32),np.array([1.]))
        for n in (list(map(int,sys.argv[1:])) or [10]):process(n)

