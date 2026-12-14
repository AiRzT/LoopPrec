"""Summarize one- and two-GPU Looped-LBR and distinguish the historical records."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

def utilization(path, r):
    snap = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            t = float(row['epoch'])
            if r['start_epoch'] <= t <= r['end_epoch']:
                idx = int(row['index'])
                assert idx not in snap.setdefault(t, {})
                snap[t][idx] = int(row['util_pct'])
    cards = sorted(next(iter(snap.values())))
    assert len(cards) == 2 and all(sorted(v) == cards for v in snap.values())
    live = sum(min(v.values()) > 0 for v in snap.values())
    result = dict(samples=len(snap), both_active=live,
                  both_over_50=sum(min(v.values()) > 50 for v in snap.values()),
                  interval_s=(max(snap)-min(snap))/max(len(snap)-1, 1), cards={})
    for i, idx in enumerate(cards):
        series = [v[idx] for v in snap.values()]
        fp32, fp64 = r['h8_calls_per_gpu'][i]
        assert fp32 > 0 and fp64 > 0
        result['cards'][idx] = dict(mean_util_pct=mean(series), median_util_pct=median(series),
            min_util_pct=min(series), max_util_pct=max(series), owned_dof=r['owned_dof'][i],
            fp32_calls=fp32, fp64_calls=fp64, cells_per_call=r['h8_cells_per_call'][i])
    return result

def report(d, reference):
    r = json.loads((d/'lbr14.json').read_text())
    a = r['audit']
    assert r['dof'] == 103050746 == sum(r['owned_dof'])
    assert r['seed'] == -1 and r['tol'] == 1.e-8 and r['restart'] == 16
    assert r['passed'] and r['cpu_pass'] and a['fixed_max'] == 0
    assert max(r['u'], r['q'], a['fp64_u'], a['fp64_q']) <= r['tol']
    with reference.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        assert int(row['free_complex']) == r['dof'] and float(row['target']) == r['tol']
        assert max(float(row[k]) for k in ('cpu_u', 'cpu_q')) <= r['tol']
    p, q = r['allocated_GiB']
    out = dict(method='Looped-LBR', free_complex=r['dof'], gpus=2, steps=r['steps'], target=r['tol'],
        cpu_u=a['fp64_u'], cpu_q=a['fp64_q'], grid_s=r['common_s'], setup_s=r['setup_s'],
        solve_s=r['solve_s'], total_stages_s=r['stages_s'], peak_card1_GiB=p,
        peak_card2_GiB=q, sum_of_card_peaks_GiB=p+q)
    current = [dict(out,environment='host',source='lbr14.json')]
    if (d/'single14.json').is_file():
        b=json.loads((d/'single14.json').read_text())
        assert b['cpu_pass'] and b['passed'] and b['audit']['fixed_max']==0
        for k in ('dof','shape','seed','particles','penalty','tol','cap','restart'):
            assert b[k]==r[k]
        for k in ('torch','cuda','numpy','python','weights_sha256'):
            assert b['env'][k]==r['env'][k]
        assert b['comparison']['dual_field_sha256']==r['field_sha256']
        current.append(dict(out,environment='host',source='single14.json',
            gpus=1,steps=b['steps'],cpu_u=b['audit']['fp64_u'],cpu_q=b['audit']['fp64_q'],
            grid_s=b['common_s'],setup_s=b['setup_s'],solve_s=b['solve_s'],
            total_stages_s=b['stages_s'],peak_card1_GiB=b['peak_GiB'],peak_card2_GiB='',
            sum_of_card_peaks_GiB=b['peak_GiB']))
        speed={}
        for label,v,w in [('single_lbr',b['solve_s'],b['stages_s']),
                ('dual_amg',float(rows[0]['solve_s']),float(rows[0]['total_stages_s']))]:
            speed[label]=dict(solve_ratio_reference_over_dual=v/r['solve_s'],
                stages_ratio_reference_over_dual=w/r['stages_s'],
                stages_time_saved_pct=100*(1-r['stages_s']/w))
        speed['parallel_efficiency_solve']=speed['single_lbr']['solve_ratio_reference_over_dual']/2
        speed['parallel_efficiency_stages']=speed['single_lbr']['stages_ratio_reference_over_dual']/2
        (d/'speed.json').write_text(json.dumps(speed,indent=2)+'\n')
        print(speed)
    assert rows[0]['method']=='Schur-SA-AMG-mf' and rows[0]['gpus']=='2'
    for i,row in enumerate(rows):
        row.update(environment='host' if i==0 else 'container',source='reference.csv')
    with (d/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(current[0]))
        writer.writeheader()
        writer.writerows(current+rows)
    if (d/'gpu.csv').is_file():
        u=utilization(d/'gpu.csv',r)
        (d/'utilization.json').write_text(json.dumps(u,indent=2)+'\n')
        print(u)
    print(out, r.get('comparison', {}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dir',type=Path)
    p.add_argument('--reference',type=Path,default=Path(__file__).parent/'results'/'reference.csv')
    opt=p.parse_args()
    report(opt.dir,opt.reference)

