"""COMSOL 6.4, stationary -div(grad u)=0. Read only prescribed boundary values."""
import os,sys,subprocess,base64,json,csv,re,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
D=Path(__file__).resolve().parent
S=D.parent/'heat/systems'
BIN=Path(os.environ.get('COMSOL_BIN','C:/Program Files/COMSOL/COMSOL64/Multiphysics/bin/win64'))
def fmt(z):return ','.join(str(float(y)) for y in z)
def inputs(name):
    if name=='heat_100':
        return np.load(S/'heat_100_fields.npz')['bc'],10,15,300,0,[.15,.075,.0375,.025]
    single=name.startswith('fig4')
    return np.load(S/(name+'_mesh.npz'))['edge'],1 if single else 3,1.6 if single else 4.5,500 if single else 300,.1 if single else 0,[.1,.05,.025,.0125]
def run(name,graded=False):
    bc,n,w,g,pad,steps=inputs(name)
    assert bc.size==2*(int(round(w*10))+1)
    case=D/(name+('_graded' if graded else ''));case.mkdir(exist_ok=True)
    path=case/'HeatStudy.java'
    src=(D/'HeatStudy.template').read_text()
    if graded:
        steps=[.08,.06,.05,.04]
        src=src.replace('        mesh.create("tri","FreeTri");','''
        var sides=mesh.create("edg","Edge");
        sides.selection().geom("geom1",1);sides.selection().set(cp.selection("side0").entities(1)[0],cp.selection("side1").entities(1)[0]);
        var dist=sides.create("distr","Distribution");dist.selection().set(cp.selection("side0").entities(1)[0],cp.selection("side1").entities(1)[0]);
        mesh.create("tri","FreeTri");''')
        src=src.replace('size.set("hgrad",1.3)','size.set("hgrad",1.28)')
        src=src.replace('size.set("hmin",h*.1);size.set("hcurve",Math.min(.45,h/.15));','''size.set("hmin",.0002);
            size.set("hcurve",new double[]{.22,.18,.14,.11}[level]);
            dist.set("numelem",(int)Math.round(160*w)*(1<<level));''')
    for k,v in dict(TAG=name,NCELLS=n,WIDTH=w,GRID=g,OFFSET=pad,TRACE=fmt(bc),LEVELS=fmt(steps),MODEL_PATH=(case/'Plate.mph').as_posix()).items():src=src.replace(k,str(v))
    path.write_text(src,encoding='utf8')
    p=case/'progress.log';o=case/'stdout.log'
    for sub in ['tmp','prefs']:(case/sub).mkdir(exist_ok=True)
    print('compiling',name,flush=True)
    got=subprocess.run([BIN/'comsolcompile.exe',path],cwd=case,capture_output=True)
    if got.returncode or b'ERROR' in got.stdout+got.stderr or not path.with_suffix('.class').exists():
        raise RuntimeError((got.stdout+got.stderr).decode('utf8',errors='replace'))
    print('solving',name,flush=True)
    with o.open('wb') as f:
        got=subprocess.run([BIN/'comsolbatch.exe','-inputfile',path.with_suffix('.class'),'-prefsdir',case/'prefs','-tmpdir',case/'tmp','-np','8','-nosave','-batchlog',p],cwd=case,stdout=f,stderr=subprocess.STDOUT)
    if got.returncode or b'PLATE_DONE' not in o.read_bytes():
        print(o.read_bytes()[-1800:].decode('utf8',errors='replace'))
        print(p.read_bytes()[-1500:].decode('utf8',errors='replace') if p.exists() else 'no progress log')
        raise RuntimeError('batch exit '+str(got.returncode))
    return parse(name,graded)
def rel(a,b):return np.linalg.norm(a-b)/np.linalg.norm(b)*100
def parse(name,graded=False):
    bc,n,w,g,pad,steps=inputs(name)
    case=D/(name+('_graded' if graded else ''))
    lines=(case/'stdout.log').read_bytes().decode('utf8',errors='replace').splitlines()
    if n==10:
        d=np.load(S/'heat_100_grid.npz')
        points=d['points'];F=d['reference'];Y=d['noem']
    else:
        d=np.load(S/(name+'_xlsx_trace_100.npz'))
        points=d['pts'];F=d['FEM'];Y=d['full']
    vals={};rows=[]
    for line in lines:
        if not line.startswith('RESULT '):continue
        _,tag,i,h,tri,ndof,count,E,tm,ts=line.split()
        assert name==tag and int(count)==len(points)
        raw=base64.b64decode(''.join(x.split()[-1] for x in lines if x.startswith('FIELD '+i+' ')),validate=True)
        arr=np.frombuffer(raw,dtype='>f8').reshape(3,len(points)).astype(float)
        assert np.isfinite(arr).all()
        vals['level'+i]=arr
        row=dict(case=name,level=i,h=float(h),ntri=int(tri),stored_length=int(ndof),points=int(count),energy=float(E),mesh_s=float(tm),study_s=float(ts),
                 FEM_P1_pct=rel(F,arr[0]),NOEM_pct=rel(Y,arr[0]),delta_field_pct='',delta_grad_pct='',delta_energy_pct='')
        if int(i)>0:
            prev=vals['level'+str(int(i)-1)]
            row.update(delta_field_pct=rel(prev[0],arr[0]),delta_grad_pct=rel(prev[1:],arr[1:]),delta_energy_pct=100*abs(rows[-1]['energy']/float(E)-1))
        rows.append(row);print(row,flush=True)
    assert len(rows)==len(steps)
    np.savez_compressed(case/'values.npz',points=points,bc=bc,**vals)
    with (case/'convergence.csv').open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
if __name__=='__main__':
    for case in sys.argv[1:] or ['fig4b','fig4c','fig5b','heat_100']:
        if case.startswith('parse-'):parse(case[6:].removesuffix('_graded'),case.endswith('_graded'))
        else:run(case.removesuffix('_graded'),case.endswith('_graded'))

