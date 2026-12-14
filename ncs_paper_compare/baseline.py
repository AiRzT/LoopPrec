"""Re-score existing dual-GPU Biot runs. No external solver and no newly timed trials."""
from pathlib import Path
import csv
import json
import hashlib
from collections import defaultdict

D = Path(__file__).resolve().parent
root = D.parent
F = root / 'ncs_flume/results/freq4'
Y = root / 'ncs_flume/results/yangfine'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def write(file,rows):
    with (D/file).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def run():
    fe,ye=[json.loads((p/'environment.json').read_text(encoding='utf8')) for p in (F,Y)]
    assert fe['weights']==ye['checkpoint_sha256']
    assert fe['tol']==ye['tol']==1.e-8 and fe['restart']==ye['restart']==16
    assert fe['gpus']==ye['gpus'] and len(fe['gpus'])==2
    h=hashlib.sha256((root/'ncs_flume/freq_inputs/looped_f.pt').read_bytes()).hexdigest()
    assert h==fe['weights']
    samples=[]
    grouped=defaultdict(list)
    for folder,file,kind in [(F,'errors.csv','pipe'),(Y,'runs.csv','no_pipe')]:
        for v in read(folder/file):
            pipe=kind=='pipe'
            case=v['case'] if pipe else 'Yang-'+v['test']
            d=dict(case=case,geometry=kind,dof=int(v['dof']),tol=fe['tol'],
                   T_s=None if pipe else v['T_s'],current_m_s=None if pipe else v['U_m_s'],
                   combined_grid_s=None if pipe else float(v['mesh_s_both']))
            for m in ('lbr','amg'):
                ru,rq=(float(v[m+'_cpu_'+x]) for x in ('u','q'))
                assert 0<=ru<=fe['tol'] and 0<=rq<=fe['tol']
                a=float(v[m+'_setup_s'])
                s=float(v[m+('_solve_s' if pipe else '_s')])
                assert a>=0 and s>0
                b=float(v[m+'_grid_s']) if pipe else None
                if pipe:assert abs(a+b+s-float(v[m+'_stages_s']))<1e-7
                d.update({m+'_r_u':ru,m+'_r_q':rq,m+'_steps':int(v[m+'_steps']),
                          m+'_grid_s':b,m+'_setup_s':a,m+'_iterate_s':s,
                          m+'_setup_iterate_s':a+s,m+'_three_stages_s':a+b+s if pipe else None})
            d['amg_over_lbr_setup_iterate']=d['amg_setup_iterate_s']/d['lbr_setup_iterate_s']
            d['network_checkpoint_sha256']=h
            samples.append(d)
            if not pipe:
                grouped[v['T_s']].append((d,int(v['new_amg_hierarchy'])))
    assert len(samples)==50 and len(grouped)==9
    reuse=[]
    summary=[]
    def score(label,entries):
        r=dict(group=label,n=len(entries))
        for k in ['setup_s','iterate_s','setup_iterate_s','three_stages_s']:
            x,y=[sum(d[m+'_'+k] for d in entries) if all(d[m+'_'+k] is not None for d in entries) else None for m in ['lbr','amg']]
            r.update({'lbr_'+k:x,'amg_'+k:y,'amg_over_lbr_'+k:y/x if x else None})
        return r
    summary.append(score('pipe_5_independent_setups',[d for d in samples if d['geometry']=='pipe']))
    for t,group in grouped.items():
        assert [a[1] for a in group]==[1,0,0,0,0]
        assert [float(a[0]['current_m_s']) for a in group]==[-.2,-.1,0.,.1,.2]
        for n in range(1,6):
            reuse.append(score('Yang_T_'+t,[d for d,_ in group[:n]]))
    for n in range(1,6):
        rows=[x for x in reuse if x['n']==n]
        r=score('Yang_'+str(n)+'_loads_per_matrix',[d for group in grouped.values() for d,_ in group[:n]])
        assert abs(sum(x['lbr_setup_iterate_s'] for x in rows)-r['lbr_setup_iterate_s'])<1.e-9
        summary.append(r)
        print(n, *(round(r[m+'_setup_iterate_s'],4) for m in ('lbr','amg')),
              'LBR wins in',sum(x['amg_over_lbr_setup_iterate_s']>1 for x in rows),'of',len(rows))
    write('individual.csv',samples)
    write('loads_per_matrix.csv',reuse)
    write('summary.csv',summary)
    print('max block residual',max(a[m+'_r_'+k] for a in samples for m in ('lbr','amg') for k in ('u','q')))
    print(summary[0])
if __name__=='__main__':run()
