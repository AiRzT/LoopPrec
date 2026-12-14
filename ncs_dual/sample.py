"""Sample the 103M LBR solution on the exact historical comparison lattice."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from realistic_3d.realistic_mpm_3d import RealisticFlume3DConfig,build_stretched_nodes_1d

def read(path):return json.loads(path.read_text())

def main(fieldfile,d,prev):
    r=read(d/'lbr14.json')
    a=read(prev/'ncs_amg14/results/amg14.json')
    b=read(prev/'ncs_lbr/results/g14/g14_case-1_packed_lbr_r1.json')
    assert a['case']==b['seed']==r['seed']==-1 and r['dof']==103050746
    for other in (a,b):
        for k in ['dof','shape','tol','penalty','particles','restart']:
            assert other[k]==r[k]
        np.testing.assert_allclose([r['bu'],r['bq'],*r['history'][0]],
                                   [other['bu'],other['bq'],*other['history'][0]],rtol=1e-11)
    h=hashlib.sha256()
    with fieldfile.open('rb') as f:
        for buf in iter(lambda:f.read(2**22),b''):h.update(buf)
    assert r['field_sha256']==h.hexdigest()
    ref=np.load(prev/'ncs_amg14/results/amg_samples.npz',allow_pickle=False)
    single=np.load(prev/'ncs_amg14/reference/lbr_stride3.npz',allow_pickle=False)
    for k in 'xyz':np.testing.assert_array_equal(ref[k],single[k])
    axes=build_stretched_nodes_1d(RealisticFlume3DConfig(nx_node=560,ny_node=168,nz_node=280))
    field=np.load(fieldfile,mmap_mode='r',allow_pickle=False)
    assert field.shape==(4,280,168,560) and field.dtype==np.complex128
    pt=np.stack(np.meshgrid(*(ref[k] for k in 'zyx'),indexing='ij'),axis=-1)
    sample=np.stack([RegularGridInterpolator(axes[::-1],v)(pt) for v in field])
    mask=ref['valid']
    np.savez_compressed(d/'lbr_samples.npz',field=sample,x=ref['x'],y=ref['y'],z=ref['z'],valid=mask)
    out=dict(field_sha256=h.hexdigest(),points=int(mask.sum()),file_bytes=fieldfile.stat().st_size)
    for name,source in [('single_lbr',single),('dual_amg',ref)]:
        out[name]={}
        for key,s in [('rel_u',slice(0,3)),('rel_q',slice(3,4))]:
            other=source['field'][s][:,mask]
            out[name][key]=float(np.linalg.norm(sample[s][:,mask]-other)/np.linalg.norm(other))
    (d/'samples_check.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))

