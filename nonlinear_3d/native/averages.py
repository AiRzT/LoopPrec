from pathlib import Path
import json,sys,subprocess,shutil
import numpy as np
from launch import BIN,ROOT,decode
cases=sys.argv[1:]
build='--build' in cases
if build:
    cases.remove('--build')
    p=subprocess.run([BIN/'comsolcompile.exe',ROOT/'SoilAverages.java'],cwd=ROOT,capture_output=True)
    if p.returncode or b'ERROR' in p.stdout+p.stderr: raise RuntimeError(p.stdout+p.stderr)
options=[json.loads((ROOT/f'{name}.json').read_text()) for name in cases]
d=ROOT/('post_'+'_'.join(cases))
d.mkdir(exist_ok=True)
for f in ['prefs','tmp']:(d/f).mkdir(exist_ok=True)
(d/'prefs/comsol.prefs').write_text('security.external.filepermission=full\n',encoding='ascii')
shutil.copyfile(ROOT/'SoilAverages.class',d/'SoilAverages.class')
(d/'jobs.properties').write_text('root='+ROOT.as_posix()+'\ncases='+','.join(f"{o['name']}:{o['level']}:{o['spw']}" for o in options)+'\n',encoding='utf8')
progress=d/'progress.log'
cmd=[BIN/'comsolbatch.exe','-inputfile',d/'SoilAverages.class','-prefsdir',d/'prefs','-tmpdir',d/'tmp','-np','5','-nosave','-batchlog',progress]
with (d/'stdout.log').open('wb') as log:
    proc=subprocess.run(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT)
out=decode(d/'stdout.log')
print(out[-700:],decode(progress)[-800:],flush=True)
assert not proc.returncode and 'COMPLETE' in out
for name in cases:
    z=np.loadtxt(ROOT/(name+'_global.csv'),delimiter=',',skiprows=1)
    assert z.shape==(65,12) and np.isfinite(z).all()
    assert np.allclose(z[:,1],z[:,0]*json.loads((ROOT/'params.json').read_text())['period'])
    assert np.allclose(z[:,3]*.7+z[:,4],1.)
    print(name,z[-1])
