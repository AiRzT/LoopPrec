"""Verify the delivered 14x complex128 NPY on CPU, independently of the GPU history."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import strict as st
from operator_h8 import build_mesh, refined_surface
from cpu_check import check

def main():
    p=argparse.ArgumentParser()
    p.add_argument('field',nargs='?',type=Path,
                   default=st.HERE/'results/polished/g14_case-1_packed_lbr_r1.npy')
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--record',type=Path,
                   default=st.HERE/'results/polished/g14_case-1_packed_lbr_r1.json')
    opt=p.parse_args()
    row=json.loads(opt.record.read_text())
    if not (row['scale']==14 and row['seed']==-1 and row['tol']==1e-10):
        raise ValueError('Expected the ID 14x precision record')
    with opt.field.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    if sha!=row['npy_sha256']:
        raise ValueError('Field hash differs from its recorded SHA-256')
    x=np.load(opt.field,mmap_mode='r',allow_pickle=False)
    case=st.ex.bench.sample(-1)[0]
    cfg,axes,info=build_mesh(case,14)
    refined_surface(case,cfg,axes,info,14)
    dof=sum(int(info[k].sum()) for k in st.ex.sc.FREE)
    if dof!=row['dof'] or len(info['pen_w'])!=row['penalty']:
        raise ValueError('Grid mismatch')
    result=check(cfg,axes,info,x,threads=opt.threads)
    print(json.dumps(dict(sha256=sha,dof=dof,**result),indent=2))
    if max(result['fp64_u'],result['fp64_q'])>row['tol']:
        raise ArithmeticError('Independent residual failed')
if __name__=='__main__':
    main()

