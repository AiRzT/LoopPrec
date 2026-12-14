"""Targeted post hoc check of the only extra successful case vs fixed coefficients."""
from feedback import *
import csv
from run import trial
@torch.inference_mode()
def main():
    nets=load_feedback()
    torch.manual_seed(134)
    out=HERE/'sensitivity'
    out.mkdir(exist_ok=True)
    methods=['schur','schur_table','fixed_schur','contract','bottom_j12','gmg']
    warm=Grid(pr.case(7,'base'),2)
    for m in methods:
        pc,_=specific(warm,m,nets)
        op,_=en.capture(warm,pc)
        fg.solve(warm,op,4,4)
        del pc,op
    run.make_pc=specific
    start=en.now()
    g=Grid(pr.case(21,'g100'),2)
    build=en.now()-start
    allrows=[]
    for j,m in enumerate(np.random.default_rng(120051).permutation(methods)):
        record,_=trial(g,str(m),nets,2048,64,build,j)
        (out/(m+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False))
        allrows.extend(dict(ix=21,mode='g100',**r) for r in record['rows'])
        y=allrows[-1]
        print(m,y['steps'],y['passed'],y['cpu_u'],y['cpu_q'],y['total_s'],flush=True)
    with (out/'cap2048.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]))
        w.writeheader();w.writerows(allrows)
if __name__=='__main__':main()
