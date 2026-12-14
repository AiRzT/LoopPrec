"""Read server records, independently sample the computed field and compare equal tolerances."""
import sys,hashlib,csv,json
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from build import st, ROOT
from realistic_3d.realistic_mpm_3d import RealisticFlume3DConfig,build_stretched_nodes_1d

D=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'ncs_amg14/results'
H=ROOT/'ncs_lbr/results'
def read(path):return json.loads(path.read_text())
a=read(D/'amg14.json')
b=read(H/'g14/g14_case-1_packed_lbr_r1.json')
c=read(H/'b14/g14_case-1_packed_fixed_r1.json')
assert a['case']==b['seed']==c['seed']==-1 and a['dof']==103050746
assert a['shape']==[560,168,280] and a['tol']==1e-8 and a['restart']==16
for other in (b,c):
    for k in ['dof','shape','tol','penalty','particles','restart']:
        assert a[k]==other[k]
    np.testing.assert_allclose([a['bu'],a['bq'],*a['history'][0]],
                               [other['bu'],other['bq'],*other['history'][0]],rtol=1e-11)
parts=a['build']['parts']
assert len(a['build']['rebuilt'])==7
ku=sum(p['nnz']*(1 if p['block'][0]==p['block'][1] else 2) for p in parts if p['block']!='33')
assert ku==6195145604
assert next(r['nnz'] for r in parts if r['block']=='33')==692744438
table=[]
for method,r in [('Schur-SA-AMG-mf',a),('Looped-LBR',b),('Looped-fixed',c)]:
    assert r['passed'] and r['cpu_pass'] and r['audit']['fixed_max']==0
    assert max(r['u'],r['q'],r['audit']['fp64_u'],r['audit']['fp64_q'])<=r['tol']
    amg=r is a
    mem=r['allocated_GiB'] if amg else [r['peak_GiB']]
    mesh=(r['build']['mesh_s']+r['gpu_grid_s']) if amg else r['common_s']
    setup=(r['build']['setup_s']+r['gpu_setup_s']) if amg else r['setup_s']
    row=dict(method=method,free_complex=r['dof'],gpus=len(mem),steps=r['steps'],target=r['tol'],
        cpu_u=r['audit']['fp64_u'],cpu_q=r['audit']['fp64_q'],grid_s=mesh,setup_s=setup,
        solve_s=r['solve_s'],total_stages_s=mesh+setup+r['solve_s'],peak_card1_GiB=mem[0],
        peak_card2_GiB=mem[1] if len(mem)>1 else '',sum_of_card_peaks_GiB=sum(mem))
    table.append(row)
    print(method, row)
with open(D/'comparison.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
case=st.ex.bench.sample(-1)[0]
cfg=RealisticFlume3DConfig(nx_node=560,ny_node=168,nz_node=280)
axes=build_stretched_nodes_1d(cfg)
ref=np.load(ROOT/'ncs_amg14/reference/lbr_stride3.npz',allow_pickle=False)
fieldfile=Path(sys.argv[1])
x=np.load(fieldfile,mmap_mode='r',allow_pickle=False)
assert x.shape==(4,280,168,560) and x.dtype==np.complex128
z,y,u=np.meshgrid(*(ref[k] for k in 'zyx'),indexing='ij')
pt=np.stack([z,y,u],axis=-1)
dist=np.hypot(z-case['zc'],u-case['xc'])-cfg.pipe_radius
valid=ref['active'] & (dist>0.)
sample=np.stack([RegularGridInterpolator(axes[::-1],v)(pt) for v in x])
np.savez_compressed(D/'amg_samples.npz',field=sample,x=ref['x'],y=ref['y'],z=ref['z'],valid=valid)
diff={}
for key,m in [('soil',valid),('within_5cm',valid&(dist<=.05))]:
    diff[key]=dict(points=int(m.sum()))
    for name,s in [('displacement',slice(0,3)),('pressure',slice(3,4))]:
        refv=ref['field'][s][:,m]
        diff[key][name]=float(np.linalg.norm(sample[s][:,m]-refv)/np.linalg.norm(refv))
        assert np.isfinite(diff[key][name])
h=hashlib.sha256()
with fieldfile.open('rb') as f:
    for buf in iter(lambda:f.read(2**22),b''):h.update(buf)
diff.update(amg_field_sha256=h.hexdigest(),lbr_source_sha256=str(ref['source_sha256']),file_bytes=fieldfile.stat().st_size)
st.save(D/'field_check.json',diff)
print('field',diff)

