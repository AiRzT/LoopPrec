from loopsolve import *
from heat_bench import assemble,interp
S=root/'heat/systems'
def panel(tag):
    z=np.load(S/(tag+'_mesh.npz'))
    f=np.load(S/(tag+'_xlsx_trace_100.npz'))
    xy=z['xy'];fixed=z['i'];bc=z['edge'];tri=z['tri']
    free=np.setdiff1d(np.arange(len(xy)),fixed)
    A0=assemble(xy,tri);A=A0[free][:,free].tocsr()
    b=-A0[free][:,fixed]@bc
    P=interp(xy,f['pts'])
    mask=np.zeros(len(free),bool)
    for c in z['c']:
        mask|=np.max(abs(xy[free]-c),1)<.4
    def grid(x):
        v=np.empty(len(xy));v[free]=x;v[fixed]=bc
        return P@v
    rows=[];ans={}
    opts=['lu','jacobi','loop','loop_lbr']
    for rep in range(3):
        for method in opts[rep:]+opts[:rep]:
            x,t,prep,k,a,c=run(A,b,mask,method)
            res=norm(A@x-b)/norm(b)
            if rep==0:ans[method]=grid(x)
            assert res<1.01e-8
            rows.append(dict(case=tag,n=len(b),method=method,repeat=rep,outer=1,inner=k,attempted=a,accepted=c,setup_s=prep,total_s=t,residual=res,passed=int(res<1.01e-8),field_pct=100*norm(ans[method]-ans['lu'])/norm(ans['lu']),public_net_pct=100*norm(f['full']-ans['lu'])/norm(ans['lu'])))
    np.savez_compressed(out/(tag+'.npz'),**ans)
    print(tag,rows[-2],flush=True)
    with (out/(tag+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        mlp(*np.ascontiguousarray(theta['test'][0].astype(float).T),np.ones(64),*par)
        aggregates(np.array([0,1],np.int32),np.array([0],np.int32),np.array([1.]))
        for tag in ('fig4b','fig4c','fig5b'):panel(tag)

