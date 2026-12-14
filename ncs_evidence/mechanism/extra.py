"""Supplementary controls using exactly solve.solve and its stopping rules."""
from solve import *

class Extended(Problem):
    def correct(self,r,kind):
        if kind=="complex_part":
            br=super().correct(r,"full")
            bir=super().correct(1j*r,"full")
            return .5*(br-1j*bir)
        return super().correct(r,kind)

@torch.inference_mode()
def run_more():
    m=Models()
    results=[]
    t=time.perf_counter()
    for i in [j for z in zip(range(12),range(12,24)) for j in z]:
        p=Extended(m,IDS[i])
        for name in ("no_q_to_u","no_u_to_q","complex_part"):
            row=solve(p,name)
            row["model_calls"]=row["steps"]*2
            results.append(row)
            print(p.name,name,row["steps"],row["passed"],round(time.perf_counter()-t,2),flush=True)
        dump("fg_extra.csv",results)
        del p

if __name__=="__main__":
    run_more()
