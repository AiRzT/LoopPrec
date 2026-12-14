"""Connect the stress operators to the existing common FGMRES driver, process-local."""
import problem as pr
import sys
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
import torch
D=pr.HERE
sys.path[:0]=[str(D/'ops'),str(pr.ROOT/'ncs_evidence/scale')]
import engine as en
import importlib.util
_spec=importlib.util.spec_from_file_location('stress_fgmres',pr.ROOT/'ncs_evidence/scale/run.py')
fg=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fg)
from assembly_stress import assemble
from cpu_check import check
en.h8.build_mesh=pr.build
en.strict.ex.assemble=assemble

@lru_cache(None)
def gpu_op():
    fn=ct.CDLL(str(D/'ops/compiled/h8.dll')).apply_h8
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*5+[ct.c_double]*4+[ct.c_void_p]*3
    fn.restype=ct.c_int
    return fn

class Grid(en.Grid):
    def launch(self,mode,x,y):
        code=gpu_op()(mode,*self.args,self.cfg.az,x.data_ptr(),y.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if code:raise RuntimeError(f'CUDA launch {code}')
    def initial(self):
        x=super().initial()
        if self.case.get('lift',False):x[3,0,:-1].zero_()
        return x
en.Grid=Grid

@lru_cache(None)
def checker(az):
    fn=ct.CDLL(str(D/'ops/compiled/check.dll')).biot_check
    def ptr(t):return np.ctypeslib.ndpointer(dtype=t,flags=('C_CONTIGUOUS','ALIGNED'))
    r,c,i,m=map(ptr,(np.float64,np.complex128,np.int64,np.bool_))
    fn.argtypes=([ct.c_int]*4+[ct.c_int64]+[ct.c_double]*4+[r]*5+[c]*3+[i,r,r]+[m]*4+[c,c,r])
    fn.restype=None
    return lambda *args:fn(*args[:8],az,*args[8:])

def verify(g,x):
    en.cpu_check._kernel=lambda:checker(g.cfg.az)
    return check(g.cfg,g.axes,g.info,x,threads=4)

def diagnostic(g):
    blocks=en.adapter._blocks(g)
    mv=en.adapter._check(g,blocks)
    expected=np.concatenate([np.abs(b.diagonal()) for b in (blocks[0],blocks[3])])
    calc=g.diag[g.mask].cpu().numpy()
    err=float(np.max(np.abs(calc/expected-1)))
    v=torch.randn(g.shape,device='cuda',dtype=torch.complex128)*g.mask
    x=g.initial()+.005*v
    check=verify(g,x[:,0].cpu().numpy())
    q=[check['fp64_u'],check['fp64_q']]
    gap=float(np.max(np.abs(np.array(g.residual(x)[1])/q-1)))
    assert mv<1.e-8 and gap<1.e-9 and err<1.e-5,(mv,gap,err)
    return dict(matvec=mv,diag=err,check=gap)
if __name__=='__main__':
    import json
    torch.manual_seed(19)
    tests={}
    with torch.inference_mode():
        for mode in pr.PROFILES:
            g=Grid(pr.case(4,mode),1)
            tests[mode]=diagnostic(g)
            print(mode,tests[mode])
        g=Grid(pr.case(16,'az4'),2)
        tests['az4_s2']=diagnostic(g)
        # Compare to the previous scalar-isotropic operator on the exact same vector.
        iso=Grid(pr.case(4,'base'),1)
        y=torch.randn(iso.shape,device='cuda',dtype=torch.complex128)*iso.mask
        ref=iso(y)
        old=en.h8.Grid(iso.case,1,refine=False)
        diff=float((ref-old(y)).norm()/ref.norm())
        assert diff<1.e-10,diff
        tests['original_vs_tensor_identity']=diff
        print(tests['az4_s2'],diff)
        (D/'operator_check.json').write_text(json.dumps(tests,indent=2))
