"""Sensitivity when DeepONet damping hits the edge of the initial grid.
Rerun common controls in the same randomized timing block, no tuning on test fields.
"""
import fg
from fg import *
D=HERE/'extended'

def trial(s):
    mode='hybrid' if s==1 else 'mg'
    p=[]
    for a in ([1/16,1/64,1/256,1/1024] if s==1 else [1/64,1/256,1/1024]):
        for w in (.3,.4) if s==1 else (.3,):
            p.append(('lower_don',mode,'don',w,a,False))
    if s==2:
        for a in [1/16,1/64,1/256,1/1024]:p.append(('add_damped','add','don',0.,a,False))
    for w in (.2,.3,.4):
        p.append(('two_j',mode,'jac',w,-1.,False))
        if s==1:p.append(('three_j',mode,'jac',w,0.,False))
    return p
@torch.inference_mode()
def run(s):
    D.mkdir(exist_ok=True)
    nets=models()
    rows=[]
    for name in CAL:
        data=make_data(name,s,nets)
        for opt in trial(s):
            info,_,_=solve(data,opt,cap=160 if s==1 else (260 if opt[1]=='add' else 112))
            rows.append(info)
        del data
        save(rows,f'extended/tune{s}.csv')
        print(s,'dev',name,[r['k'] for r in rows if r['case']==name],flush=True)
    fg.options=trial
    configs=fg.pick(rows,s)
    main={opt[0]:opt for opt in json.loads((DEST/f'configs{s}.json').read_text())}
    if s==1:configs.extend([main['hybrid_loop'],main['plain_loop'],main['hybrid_don']])
    else:configs.extend([main['mg_jac'],main['mg_loop'],main['add_loop'],main['mg_don']])
    print(configs,flush=True)
    (D/f'configs{s}.json').write_text(json.dumps(configs,indent=2))
    fg.DEST=D
    sys.argv=['fg.py',str(s),'--stage','test','--reps','3' if s==1 else '1']
    fg.main()
if __name__=='__main__':run(int(sys.argv[1]))
