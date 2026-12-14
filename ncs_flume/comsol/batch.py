"""Run COMSOL Multiphysics in a dedicated work folder. Never modify user preferences."""
from pathlib import Path
import csv,ast,subprocess,os,sys
here=Path(__file__).resolve().parent
bin=Path(os.environ.get('COMSOL_BIN','C:/Program Files/COMSOL/COMSOL64/Multiphysics/bin/win64'))
model=ast.parse((here.parents[1]/'ncs_round2/yang/model.py').read_text(encoding='utf8'))
L=next(ast.literal_eval(n.value.args[0]) for n in model.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='L')
with (here/'waves.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['test','T_s','L_m'])
    for i,row in enumerate(L):
        for j,x in enumerate(row):w.writerow([5*i+j+1,(10+2*i)/10,x])
for k in ('tmp','prefs','generated'): (here/k).mkdir(exist_ok=True)
lines=(here/'waves.csv').read_text().splitlines()[1:]
source=here/'generated/YangBiot.java'
source.write_text((here/'YangBiot.java').read_text().replace('/*WAVES*/',','.join('"'+line+'"' for line in lines)))
with (here/'compile.log').open('wb') as f:
    subprocess.run([bin/'comsolcompile.exe',source],cwd=here,stdout=f,stderr=subprocess.STDOUT,check=True)
with (here/'stdout.log').open('wb') as f:
    subprocess.run([bin/'comsolbatch.exe','-inputfile',source.with_suffix('.class'),'-prefsdir',here/'prefs',
       '-tmpdir',here/'tmp','-np','6','-nosave','-batchlog',here/'progress.log'],cwd=here,stdout=f,stderr=subprocess.STDOUT,check=True)
assert b'YANG_COMPLETED' in (here/'stdout.log').read_bytes()
for k in ('medium','fine'):
    rows=[x.split(',',1)[1] for x in (here/'stdout.log').read_text(errors='replace').splitlines() if x.startswith('PROBE_'+k+',')]
    (here/('yang_'+k+'.csv')).write_text('test,depth_cm,H_re,H_im,dof,mass_balance\n'+'\n'.join(rows)+'\n')
    with (here/('yang_'+k+'.csv')).open() as f:
        data=list(csv.DictReader(f))
        assert len(data)==135 and len({(x['test'],x['depth_cm']) for x in data})==135
        print(k,len(data),max(float(x['mass_balance']) for x in data))

