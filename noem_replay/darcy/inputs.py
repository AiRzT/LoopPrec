"""Darcy panel input extraction. Run with Python having openpyxl and torch."""
import os,sys,ast,json
from pathlib import Path
for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):os.environ[var]="1"
import numpy as np
here=Path(__file__).resolve().parent
base=here.parents[1]/'ncs_paper_compare'/'noem'
pub=base/'published'
sys.path.insert(0,str(base))
systems=here/'systems'
def load(k):
    return dict(np.load(systems/(k+'.npz')))
def run():
    import darcy_bench as d
    import openpyxl
    from itertools import islice
    systems.mkdir(exist_ok=True)
    wb=openpyxl.load_workbook(pub/'fig6.xlsx',read_only=True,data_only=True)
    for sh in wb:
        key=sh.title[-1].lower()
        rows=list(islice(sh.values,1,2001))
        raw=np.array([list(ast.literal_eval(row[-6]))+[float(row[-5])] for row in rows if row[-6] is not None])
        assert len(raw)==(1761 if key=='d' else 1681)
        if key=='d':
            k,t=d.data('ellipse')
        else:
            assert np.max(abs(raw[:,:2]-d.xy))<1.e-12
            t=raw[d.bc,2]
            k=None
            if key in 'bc':
                k=np.array([row[1] for row in rows[:400]])
                old=np.load(pub/f'fig6{key}_q1.npz')
                assert np.array_equal(old['K_display'].T.ravel()[d.central],k)
        K=np.ones(1600)
        K[d.central]=k if k is not None else 0.
        ref,A,b,bound,coeff,im=d.fem(k,t)
        np.savez_compressed(systems/(key+'.npz'),xy=d.xy,bc=d.bc,free=d.free,ele=d.ele,inter=d.inter,core=d.core,central=d.central,boundary=bound,ref=ref,x=ref[d.free],K=K.reshape(40,40),b=b,author=raw)
        d.sp.save_npz(systems/(key+'_A.npz'),A)
        print(key,K.min(),K.max(),im,ref.min(),ref.max(),flush=True)
    for sh in wb:
        key=sh.title[-1].lower()
        field=np.array([float(str(row[-1]).strip(' []')) for row in sh.iter_rows(min_row=2,values_only=True)])
        assert field.size==90000
        np.savez_compressed(systems/(key+'_published.npz'),NOEM=field.reshape(300,300))
        print('grid',key,flush=True)
if __name__=='__main__':run()
