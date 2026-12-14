"""Score Yang et al. water-current responses from depth-pressure phasors.

H = pressure at depth / imposed pressure (unit pressure at box centre).
D = H at the reported current / H at zero current at the same T and depth.
Independent COMSOL output, if available, uses test,depth_cm,H_re,H_im.
"""
from pathlib import Path
import argparse
import csv
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / 'ncs_validation/benchmarks/yang_signals.csv'
DEPTHS = (6,9,15)
KEYS = {(i,d) for i in range(1,46) for d in DEPTHS}


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as fh:
        return list(csv.DictReader(fh))


def write(path, rows):
    with path.open('w',encoding='utf8',newline='') as fh:
        w = csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def observations():
    # The archived 10-cycle pressure double ratios are derived from the 45
    # workbooks. This function is only called after all numerical solves.
    data = {}
    for v in read(OBS):
        t,u,d = float(v['nominal_T_s']),float(v['nominal_U_m_s']),int(v['depth_cm'])
        i,j = round((t-1)*5),round(u*10)+2
        assert 0<=i<9 and 0<=j<5 and d in (0,*DEPTHS)
        key = (1+i*5+j,d)
        assert key not in data
        z = float(v['relative_transfer_abs'])*np.exp(1j*np.deg2rad(float(v['relative_transfer_deg'])))
        data[key] = (t,u,float(v['amplitude_mV']),float(v['fit_R2']),z)
    assert len(data)==180
    return data


def score(dest, comsol=None):
    values = read(dest/'transfer.csv')
    H = {}
    for method in ('LBR','AMG','LU'):
        save = {}
        for v in values:
            key = int(v['test']),int(v['depth_cm'])
            assert key not in save
            save[key] = complex(float(v[method+'_re']),float(v[method+'_im']))
        assert set(save)==KEYS
        H[method] = save
    if comsol:
        c = read(comsol)
        assert len(c)==135
        H['COMSOL']={(int(v['test']),int(v['depth_cm'])):complex(float(v['H_re']),float(v['H_im'])) for v in c}
        assert set(H['COMSOL'])==KEYS
    obs = observations()
    assert all(np.isfinite(a) and abs(a)>1e-14 for values in H.values() for a in values.values())
    result = []
    for k,d in sorted(KEYS):
        t,u,actual,r2,ref = obs[k,d]
        if u==0:continue
        baseline = (k-1)//5*5+3
        assert obs[baseline,d][1]==0 and obs[baseline,d][0]==t
        factor = obs[k,0][2]*obs[baseline,d][2]/obs[baseline,0][2]
        rec = dict(test=k,T_s=t,U_m_s=u,depth_cm=d,obs_mV=actual,fit_R2=r2,
                   obs_D_re=ref.real,obs_D_im=ref.imag,obs_D_abs=abs(ref),obs_D_deg=np.angle(ref,deg=True))
        pred = {label:series[k,d]/series[baseline,d] for label,series in H.items()}
        pred['null'] = 1+0j
        for name,z in pred.items():
            rec.update({name+'_D_re':z.real,name+'_D_im':z.imag,name+'_D_abs':abs(z),
                        name+'_D_deg':np.angle(z,deg=True),name+'_err':abs(z-ref),
                        name+'_phase_err_deg':abs(np.angle(z/ref,deg=True)),
                        name+'_mV':factor*abs(z)})
        result.append(rec)
    assert len(result)==108
    rows=[]
    for subset in ('all','opposing','following',*DEPTHS):
        group = [v for v in result if subset in ('all',v['depth_cm'],
                            'opposing' if v['U_m_s']<0 else 'following')]
        def med(col):
            return float(np.median([v[col] for v in group]))
        for name in (*H,'null'):
            row = dict(subset=subset,method=name,n=len(group),D_median=med(name+'_err'),
                phase_deg_median=med(name+'_phase_err_deg'),
                better_both=bool(med(name+'_err')<med('null_err') and
                                 med(name+'_phase_err_deg')<med('null_phase_err_deg')))
            rows.append(row)
    write(dest/'observations.csv',result)
    write(dest/'scores.csv',rows)
    summary = dict(physical_cases=45,zero_current_cases=9,evaluated_cases=36,
        evaluated_observations=len(result),effective_response='double ratio D',
        metrics=[v for v in rows if v['subset']=='all'],
        max_H_difference={name:float(max(abs(H['LBR'][k]-ref[k]) for k in KEYS))
                          for name,ref in H.items() if name!='LBR'})
    (dest/'accuracy.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('Yang observations',summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--comsol',type=Path)
    args=p.parse_args()
    score(args.out,args.comsol)

