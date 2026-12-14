"""Pair complete time levels on common physical probes, and all coefficients on a common grid."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
from case3d import *
import csv, argparse
from scipy.sparse import coo_matrix
def norm(x):return np.linalg.norm(x.ravel())
def diff(a,b):return float(100*norm(a-b)/norm(b))
def table(name,rows):
    with (here/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def interp(axes,xyz):
    col=[];val=[];rows=[]
    nodes=list(map(len,axes))
    for j,point in enumerate(xyz[:,::-1]):
        ii=[np.clip(a.searchsorted(x)-1,0,len(a)-2) for a,x in zip(axes,point)]
        w=[(x-a[i])/(a[i+1]-a[i]) for a,x,i in zip(axes,point,ii)]
        assert min(w)>=-1.e-7 and max(w)<=1+1.e-7
        for add in np.ndindex(2,2,2):
            col.append(np.ravel_multi_index(np.add(ii,add),nodes))
            val.append(np.prod(np.where(add,w,1.-np.array(w))))
            rows.append(j)
    return coo_matrix((val,(rows,col)),(len(xyz),np.prod(nodes))).tocsr()
def samples(folder):
    out=here/folder
    m=json.loads((out/'meta.json').read_text())
    assert m['completed']==m['steps']
    class Slim(Problem):
        def assemble(self): pass
    s=Slim(*(m[k] for k in ('nx','ny','nz','spw')))
    g=s.geom
    xyz=np.loadtxt(native/'points.xyz')
    I=interp(s.axes,xyz)
    jj=[np.unique(z,return_inverse=True) for z in (g.mp_z,g.mp_y,g.mp_x)]
    M=interp([x[0] for x in jj],xyz)
    order=np.argsort(np.ravel_multi_index(tuple(j[1] for j in jj),[len(j[0]) for j in jj]))
    assert M.shape[1]==len(order)
    assert np.min(M@s.active[order].astype(float))>.999999
    t=np.arange(m['steps']+1)*s.dt
    top=g.node_xyz[g.is_top,:2]@np.array([s.spec.kx,s.spec.ky])
    metrics={}
    for name in m['methods']:
        raw=np.load(out/(name+'.npz'))
        d=raw['d']
        x=raw['x']
        assert np.isfinite(x).all() and np.isfinite(d).all()
        log=np.genfromtxt(out/(name+'.csv'),delimiter=',',names=True)
        assert len(log)==m['steps'] and log['max_linear'].max()<=m['tol'] and log['rate_dt'].max()<=1.0e-7 and log['source_residual_bound'].max()<=2*m['tol']
        y=np.zeros((len(t),len(xyz),4))
        D=np.zeros(y.shape[:2])
        for i in range(0,len(x),32):
            j=min(i+32,len(x))
            state=np.zeros((j-i,4*g.n_nodes))
            state[:,s.mask]=x[i:j]
            state[:,3*g.n_nodes:][:,g.is_top]=log['amplitude'][i:j,None]*np.sin(2*np.pi*t[i+1:j+1,None]/s.spec.period-top)
            yp=(I@state.reshape(-1,g.n_nodes).T).T.reshape(j-i,4,-1)
            y[i+1:j+1]=yp.transpose(0,2,1)
            D[i+1:j+1]=(M@d[i:j,order].T).T
        u=y[:,:,:3]*(s.spec.p0_pa/s.cfg.shear_modulus)
        p=y[:,:,3]*s.spec.p0_pa
        G=1-s.cfg.softening_alpha*d.max(1)
        weight=s.data['vol_mp']/s.data['vol_mp'].sum()
        Dmean=d@weight
        np.savez_compressed(out/(name+'_points.npz'),xyz=xyz,t=t,u=u,p=p,D=D,minG=np.r_[1.,G],Dmean=np.r_[0.,Dmean])
        # Last 72 points comprise six x, three y, four z levels.
        yp=p[:,3:].reshape(len(t),6,3,4)
        yu=u[:,3:].reshape(len(t),6,3,4,3)
        h=m['stats'][name]
        stats=dict(total_s=m['common']+m['setup'][name]+h['elapsed'],pic_avg=float(np.mean(log['picard'])),pic_max=int(log['picard'].max()),
                   dt_rate=float(log['rate_dt'].max()),p_bound=float(log['source_residual_bound'].max()),
                   minG=float(G.min()),Dmean=float(Dmean[-1]),Dhalf_volume=float((d[-1]>.5)@weight),
                   max_p=float(np.max(abs(p))),max_u_m=float(np.max(np.linalg.norm(u,axis=-1))),
                   p_transverse_pct=100*norm(yp-yp.mean(2,keepdims=True))/norm(yp),
                   u_transverse_pct=100*norm(yu-yu.mean(2,keepdims=True))/norm(yu),Dmin=float(d.min()),Dmax=float(d.max()))
        metrics[name]=stats
        print(folder,name,stats)
    if 'loop' in m['methods']:
        q=np.load(out/'loop.npz')
        x=q['x'];d=q['d']
        w=s.nu
        for name in m['methods']:
            if name=='loop':continue
            ref=np.load(out/(name+'.npz'))
            b=ref['x'];r=ref['d']
            dd={}
            for key,f,h in [('u',x[:,:w],b[:,:w]),('p',x[:,w:],b[:,w:]),('D',d,r)]:
                dd[key]=diff(f,h);dd[key+'_final']=diff(f[-1],h[-1])
                dd[key+'_max_step']=float(100*np.max(np.linalg.norm(f-h,axis=1)/np.maximum(np.linalg.norm(h,axis=1),1.e-18)))
                dd['wave_'+key]=[diff(f[i:i+m['spw']],h[i:i+m['spw']]) for i in range(0,len(x),m['spw'])]
            l1=np.genfromtxt(out/'loop.csv',delimiter=',',names=True)
            l2=np.genfromtxt(out/(name+'.csv'),delimiter=',',names=True)
            sec=lambda z:z['seconds'].reshape(-1,m['spw']).sum(-1)
            dd['wins']=int((sec(l1)<sec(l2)).sum())
            dd['median_wave_ratio']=float(np.median(sec(l1)/sec(l2)))
            dd['total_ratio']=metrics['loop']['total_s']/metrics[name]['total_s']
            metrics[name]['loop_against']=dd
            print(name,dd)
    (out/'summary.json').write_text(json.dumps(metrics,indent=2))
def read(key):
    file=native/(key+'.npz') if '/' not in key else here/(key+'_points.npz')
    with np.load(file) as f:return {k:f[k] for k in f.files}
def compare(a,b):
    A=read(a);B=read(b)
    assert np.allclose(A['xyz'],B['xyz'])
    n=len(A['t'])-1
    r=(len(B['t'])-1)//n
    assert r>=1 and np.allclose(A['t'],B['t'][::r],rtol=1e-7,atol=1e-9)
    data=dict(a=a,ref=b,steps=n,ratio=r)
    points=[dict(a=a,ref=b,i=i+1,x=x,y=y,z=z) for i,(x,y,z) in enumerate(A['xyz'])]
    for key in ('u','p','D'):
        x=A[key][1:];y=B[key][r::r]
        data[key+'_pct']=diff(x,y)
        data[key+'_last_pct']=diff(x[-1],y[-1])
        for j,row in enumerate(points):
            row[key+'_pct']=diff(x[:,j],y[:,j])
            row[key+'_maxAbs']=np.abs(x[:,j]-y[:,j]).max()
        data[key+'_worst_pt_pct']=max(z[key+'_pct'] for z in points)
    print(a,b,*(round(data[k+'_pct'],5) for k in ('u','p','D')))
    return data,points
def volumes(tiers):
    """Soil integrals at cycle ends. Unlike the probe test, collapse space BEFORE comparison."""
    sources={}
    for code in tiers:
        path=native/(code+'_global.csv')
        if path.exists():
            g=np.genfromtxt(path,delimiter=',',names=True)
            assert np.allclose(g['wave'],np.arange(65))
            assert np.allclose(g['G_over_G0_mean'],1.-.7*g['D_mean'],atol=1.e-8)
            sources[code]=dict(Dmean=g['D_mean'],Drms=g['D_rms'],pRMS=g['p_rms_Pa'],uRMS=g['disp_rms_m'])
    paired=[]
    def add(a,b):
        left=sources[a];right=sources[b]
        row=dict(a=a,reference=b)
        for key in right:
            row[key+'_series_pct']=diff(left[key],right[key]) if key in left else None
        row['Dmean_final']=left['Dmean'][-1]
        row['ref_Dmean_final']=right['Dmean'][-1]
        row['Dmean_final_abs']=abs(left['Dmean'][-1]-right['Dmean'][-1])
        paired.append(row)
    for a,b in zip(tiers,tiers[1:]):
        if a in sources and b in sources:add(a,b)
    if sources:
        ref=list(sources)[-1]
        for nm in ('primary/loop','refined/gmg','coarser/gmg'):
            if (here/(nm+'_points.npz')).exists():
                sources[nm]=dict(Dmean=read(nm)['Dmean'][::16])
                add(nm,ref)
    if paired:table('volume.csv',paired)
def combined():
    tiers=[nm for nm in ('coarse','middle','fine','finer','finest') if (native/(nm+'.npz')).exists()]
    pairs=list(zip(tiers,tiers[1:]))
    pairs+=[(f,f+'32') for f in tiers if (native/(f+'32.npz')).exists()]
    if tiers:
        pairs+=[(str(path.relative_to(here)).replace('\\','/')[:-11],tiers[-1]) for folder in ('primary','coarser','refined','repeat') for path in sorted((here/folder).glob('*_points.npz'))]
    for a,b in [('coarser/gmg','primary/gmg'),('primary/gmg','refined/gmg'),('primary/gmg','halfdt/gmg')]:
        if all((here/(z+'_points.npz')).exists() for z in (a,b)):pairs.append((a,b))
    comp=[];pts=[]
    for a,b in pairs:
        row,items=compare(a,b)
        comp.append(row)
        pts+=items
    if comp:table('pairs.csv',comp);table('per_point.csv',pts)
    volumes(tiers)
if __name__=='__main__':
    for arg in sys.argv[1:]:samples(arg)
    combined()
