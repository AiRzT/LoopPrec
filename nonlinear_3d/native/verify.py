"""Verify native COMSOL exports, solution logs, and saved-state volume integrals."""
from pathlib import Path
import numpy as np
import hashlib, json, re
from launch import ROOT, decode

levels=['coarse','middle','fine','finer','finest','middle32','fine32']

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def relative(a,b):
    return 100*float(np.linalg.norm(a-b)/np.linalg.norm(b))

def check(names=levels):
    data={}; stats={}; pairs=[]
    ref=np.loadtxt(ROOT/'points.xyz')
    period=json.loads((ROOT/'params.json').read_text())['period']
    for name in names:
        meta=json.loads((ROOT/f'{name}.json').read_text())
        z=dict(np.load(ROOT/f'{name}.npz'))
        run=ROOT/name/'work'
        code=meta['level']
        n=meta['steps']; spw=meta['spw']; nd=int(meta['dof'][0])
        t=z['t']
        assert len(t)==n+1 and n==spw*64 and nd+3==meta['stored_dof']
        assert np.allclose(t,np.arange(n+1)*period/spw,atol=1.e-10,rtol=0)
        assert np.array_equal(z['xyz'],ref)
        assert z['u'].shape==(n+1,75,3) and z['p'].shape==z['D'].shape==(n+1,75)
        assert all(np.isfinite(a).all() for a in z.values())
        prog=decode(run/'logs/progress.log')
        out=decode(run/'logs/stdout.log')
        assert '6.4.0.293' in prog and 'SUITE_COMPLETE' in out and 'default ramp' not in out
        assert f'ACTIVE_COUPLING time {code} true' in out
        row=next(s for s in prog.splitlines() if s.strip().startswith(str(n)+' ')).split()
        assert row[6:9]==['2','0','0'],row
        pipe=float(next(s for s in out.splitlines() if s.startswith('PIPE_TRACE_MAX_M')).split()[-1])
        gravity,mobility,storage,weak=map(float,next(s for s in out.splitlines() if s.startswith('DARCY_CHECK')).split()[3:])
        assert abs(gravity-9.81)<1e-10 and mobility<1e-10 and storage<1e-12 and pipe<1.e-11
        model=run/f'models/Trench_{code}.mph'
        assert digest(run.parent/'TimeTrench.java')==digest(ROOT/'TimeTrench.java')
        assert model.stat().st_size>1.e6
        raw=np.fromfile(run/f'raw/time_{code}.bin',dtype='>f8').reshape(5,n+1,75)
        assert np.array_equal(raw[:3].transpose(1,2,0),z['u']) and np.array_equal(raw[3],z['p']) and np.array_equal(raw[4],z['D'])
        g=np.genfromtxt(ROOT/f'{name}_global.csv',names=True,delimiter=',')
        assert len(g)==65 and np.allclose(t[::spw],g['t_s'])
        assert np.max(np.abs(g['D_mean']*.7+g['G_over_G0_mean']-1.))<1e-10
        stat=dict(dof=nd,prisms=meta['prisms'],steps=n,spw=spw,pipe_m=pipe,mobility=mobility,storage=storage,
                 weak_scaled=weak,solves=int(row[5]),jacobians=int(row[4]),Tfail=int(row[7]),NLfail=int(row[8]),
                 sampled_D_max=float(z['D'].max()),D_at_min_G=float((1-z['minG'].min())/.7),
                 D_mean_end=float(g['D_mean'][-1]),volume_m3=float(g['vol_m3'][-1]),
                 mph_sha256=digest(model),npz_sha256=digest(ROOT/f'{name}.npz'))
        stats[name]=stat
        data[name]=dict(u=z['u'][1::1],p=z['p'][1:],D=z['D'][1:],
            **{k:g[k][1:] for k in ('D_mean','G_over_G0_mean','D_rms','p_rms_Pa','disp_rms_m')})
        print(name,nd,n,'weak',weak,'D_end',stat['D_mean_end'],flush=True)
    for a,b in [*zip(levels[:4],levels[1:5]),('middle','middle32'),('fine','fine32')]:
        if not {a,b}<=set(names):continue
        d={k:relative(v,data[b][k][1::2] if b.endswith('32') and k in ('u','p','D') else data[b][k]) for k,v in data[a].items()}
        pairs.append(dict(coarse=a,fine=b,change_percent=d))
        print(a,b,d)
    return dict(runs=stats,pairs=pairs,source_sha256={f:digest(ROOT/f) for f in ('TimeTrench.java','SoilAverages.java','launch.py','averages.py','params.json','points.xyz','soil.txt')})

if __name__=='__main__':
    summary=check()
    (ROOT/'native_audit.json').write_text(json.dumps(summary,indent=2))
