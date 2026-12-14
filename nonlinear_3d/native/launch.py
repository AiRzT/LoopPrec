"""Run one native 3D COMSOL transient calculation. No external solutions loaded."""
from pathlib import Path
import os, subprocess, json, argparse, time, re, shutil, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
BIN=Path(os.environ.get('COMSOL_BIN','C:/Program Files/COMSOL/COMSOL64/Multiphysics/bin/win64'))
def decode(p):
    data=p.read_bytes()
    for enc in ('utf8','gb18030'):
        try: return data.decode(enc)
        except UnicodeDecodeError: pass
    return data.decode('utf8',errors='replace')
def run(a):
    level=a.level
    d=ROOT/a.name
    w=d/'work'
    for s in ('inputs','logs','models','raw','prefs','tmp'): (w/s).mkdir(parents=True,exist_ok=True)
    src=ROOT/'TimeTrench.java'
    if a.build:
        proc=subprocess.run([BIN/'comsolcompile.exe',src],cwd=ROOT,capture_output=True)
        msg=proc.stdout+proc.stderr
        print(msg.decode('utf8',errors='replace'),flush=True)
        assert not proc.returncode and b'ERROR' not in msg
    tgt=d/'TimeTrench.class'
    shutil.copyfile(src.with_suffix('.class'),tgt)
    shutil.copyfile(src,d/'TimeTrench.java')
    (w/'job.properties').write_text(f'root={ROOT.as_posix()}\nwork={w.as_posix()}\ncases=time\ntiers={level}\n',encoding='utf8')
    (w/'prefs/comsol.prefs').write_text('security.external.filepermission=full\n',encoding='ascii')
    c=json.loads((ROOT/'params.json').read_text())
    c.update(regime='time',case_id='TimeTrench',lx=3.2,ly=1.2,hs=.58,pipe_radius=.05,period_s=c['period'],G0_pa=3e6,nu=.32,storage_pa_inv=2e-7,
            gamma_w=9810,gamma_sub=9500,sigma_v0_min_pa=250,max_damage_ru=.75,softening_alpha=.70,csr_rate=.65,csr_half=.08,
            steps_per_wave=a.spw,n_steps=a.steps,log10k_grid_file='soil.txt')
    (w/'inputs/time.properties').write_text(''.join(f'{k}={v}\n' for k,v in c.items()),encoding='ascii')
    xyz=np.loadtxt(ROOT/'points.xyz')
    xyz.astype('>f8').tofile(w/'inputs/time.xyz')
    progress=w/'logs/progress.log';stdout=w/'logs/stdout.log'
    assert not progress.exists(), 'Choose a new directory'
    cmd=[BIN/'comsolbatch.exe','-inputfile',tgt,'-prefsdir',w/'prefs','-tmpdir',w/'tmp','-np',str(a.np),'-nosave','-batchlog',progress]
    tic=time.monotonic()
    with stdout.open('wb') as log:
        proc=subprocess.run(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT)
    elapsed=time.monotonic()-tic
    out=decode(stdout)
    prog=decode(progress) if progress.exists() else ''
    print(out[-1600:],prog[-1700:],flush=True)
    assert not proc.returncode and 'SUITE_COMPLETE' in out
    raw=w/f'raw/time_{level}.bin'
    data=np.fromfile(raw,dtype='>f8').reshape(5,a.steps+1,len(xyz)).astype('float64')
    t,ming=np.loadtxt(w/f'raw/time_{level}_history.csv',skiprows=1,delimiter=',').T
    assert np.isfinite(data).all() and np.allclose(t,np.arange(len(t))*c['period']/a.spw)
    np.savez_compressed(ROOT/(a.name+'.npz'),t=t,xyz=xyz,u=data[:3].transpose(1,2,0),p=data[3],D=data[4],minG=ming)
    dofs=re.findall(r'(?:求解的自由度数[：:]|Number of degrees of freedom solved for:\s*)(\d+)',prog)
    e,n,mesh,solve,export=next(s.split()[3:] for s in out.splitlines() if s.startswith('TIMING_ROW '))
    summary=dict(vars(a),elapsed=elapsed,dof=dofs,stored_dof=int(n),prisms=int(e),mesh_s=float(mesh),solve_s=float(solve),export_s=float(export),minG=float(ming.min()),
        status=[s for s in out.splitlines() if s.startswith(('DARCY_CHECK','PIPE_TRACE','ACTIVE_COUPLING','TIMING_ROW'))])
    print(summary,flush=True)
    (ROOT/(a.name+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('level',choices=['c','m','f','x','xx'])
    p.add_argument('--steps',type=int,default=1024);p.add_argument('--spw',type=int,default=16)
    p.add_argument('--np',type=int,default=6);p.add_argument('--build',action='store_true')
    run(p.parse_args())
