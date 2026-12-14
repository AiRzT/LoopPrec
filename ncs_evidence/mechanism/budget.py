"""Fix FGMRES length at 16, one true residual check at the end for every run."""
import solve
from core import *

@torch.inference_mode()
def main():
    # The zero screen suppresses all intermediate true-residual checks.
    solve.CAP,solve.TAU=16,0.
    m=Models()
    rows=[]
    for name in IDS:
        p=Problem(m,name)
        for k in ("full","jac_damped","skip","head","no_deep"):
            row=solve.solve(p,k)
            assert row["steps"]==16 and row["fine_mv"]==50
            row["at_003"]=max(row["independent_ru"],row["independent_rq"])<=.003
            row.pop("passed")
            rows.append(row)
        print(name,flush=True)
    dump("budget.csv",rows)

if __name__=="__main__":
    main()
