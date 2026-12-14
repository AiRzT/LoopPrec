"""Post hoc 100-fold feedback replication. The collapsed table uses training features only."""
import sys,hashlib,json
from pathlib import Path
import train as tr
from models import *
sys.path.insert(0,str(HERE))
import run
assert Path(run.__file__).resolve()==HERE/'run.py'

def load_feedback():
    nets=load()
    train=[]
    cases=[]
    for c in tr.pairs('train',False):
        if c['stress']!='g100':continue
        train.append(features(Grid(c,1)))
        cases.append(c['index'])
    feat=torch.stack(train).mean(0)
    fixed=nets['schur'](feat)
    nets['schur_table']=lambda unused:fixed
    table=dict(zero_based_train=cases,mean=feat.cpu().tolist(),raw=fixed.cpu().tolist(),
               source=hashlib.sha256((HERE/'weights/schur.pt').read_bytes()).hexdigest())
    (HERE/'feedback_table.json').write_text(json.dumps(table,indent=2))
    return nets

def specific(g,method,nets):
    if method=='schur_table':
        pc,meta=make_pc(g,'schur',{'schur':nets[method]})
        meta['network_at_setup']=0
        return pc,meta
    return make_pc(g,method,nets)

if __name__=='__main__':
    run.load=load_feedback
    run.make_pc=specific
    run.main()
