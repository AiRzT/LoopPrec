"""Regenerate summaries and cross-check held-out directions and FGMRES records."""
import hashlib,platform,statistics,sys,csv,json,math
from pathlib import Path
from importlib.metadata import version
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
HC=ROOT/"hints_comparison"
GROUPS=("ALL","ID","OOD")
med=statistics.median
def read(p):
    with p.open("r",encoding="utf8",newline="") as f:return list(csv.DictReader(f))
def write(name,data):
    with (OUT/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
def agg(rows,fields,reduce=med):
    return {k:reduce(float(r[k]) for r in rows) for k in fields}
def pick(rows,g):
    return [r for r in rows if g=="ALL" or r["group"]==g]
def index(r):
    return r["case"],int(r["prior_jac"]),r["method"]
def direction_stats():
    ds=read(OUT/"directions.csv")
    cs=read(OUT/"common_step.csv")
    ls=read(OUT/"linearity.csv")
    assert len(ds)==1152 and len(cs)==4608 and len(ls)==96
    dmap={index(r):r for r in ds}
    assert len(dmap)==len(ds)
    assert len({(*index(r),r["rule"]) for r in cs})==len(cs)
    assert all(math.isfinite(float(r[k])) for r in cs for k in
        ("res_sq_pct","field_sq_pct","ru_sq_pct","rq_sq_pct","eu_sq_pct","eq_sq_pct"))
    for r in cs:
        d=dmap[index(r)]
        assert float(r["res_sq_pct"])<=float(d["best_r_sq_pct"])+1e-8
        assert float(r["field_sq_pct"])<=float(d["best_e_sq_pct"])+1e-8
        if r["rule"]=="weighted":
            assert abs(float(r["res_sq_pct"])-float(d["best_r_sq_pct"]))<1e-10
        if r["all_six"]=="1": assert float(d["margin_six_deg"])>0.
        for b in ("ru","rq","eu_pct","eq_pct"):
            pct=float(r[b.split("_")[0]+"_sq_pct"])
            exact=100*(1-(float(r["post_"+b])/float(d["pre_"+b]))**2)
            assert math.isclose(pct,exact,rel_tol=1e-10,abs_tol=2e-10)
    existing=read(HC/"directions.csv")
    gaps=[]
    for r in existing:
        name,i,k=index(r)
        d=dmap[name,i,"full" if k=="loop" else k]
        gaps.append(dict(case=name,prior_jac=i,method=k,
                    gap_r_pp=abs(float(r["residual_sq_removable_pct"])-float(d["best_r_sq_pct"])),
                    gap_e_pp=abs(float(r["field_sq_removable_pct"])-float(d["best_e_sq_pct"]))))
    assert len(gaps)==384
    write("replay_gap.csv",gaps)
    steps=[]
    for g in GROUPS:
        sub=pick(cs,g)
        keys=sorted({(int(r["prior_jac"]),r["rule"],r["method"]) for r in sub})
        parts={}
        for r in sub:parts.setdefault((int(r["prior_jac"]),r["rule"],r["method"]),[]).append(r)
        for i,rule,m in keys:
            rows=parts[i,rule,m]
            directions=[dmap[index(r)] for r in rows]
            assert len(rows)==(24 if g=="ALL" else 12)
            vals=agg(rows,["res_sq_pct","field_sq_pct","ru_sq_pct","rq_sq_pct","eu_sq_pct","eq_sq_pct",
                           "ux_sq_pct","uy_sq_pct","uz_sq_pct","post_eu_pct","post_eq_pct"])
            counts=agg(rows,["both_r","both_e","both_r_and_e","all_four_fields","all_six"],lambda a:int(sum(a)))
            bounds=agg(directions,["best_r_sq_pct","best_e_sq_pct"])
            feasible={k.replace("margin","feasible").replace("_deg",""):
                      sum(float(r[k])>1e-9 for r in directions)
                      for k in ("margin_r_deg","margin_r_and_e_deg","margin_six_deg")}
            full={r["case"]:r for r in parts[i,rule,"full"]}
            cmp={"full_gt_"+k:sum(float(full[r["case"]][k])>float(r[k]) for r in rows)
                     for k in ("res_sq_pct","field_sq_pct","eu_sq_pct","eq_sq_pct")}
            steps.append(dict(group=g,prior_jac=i,rule=rule,method=m,n=len(rows),**bounds,
                              **vals,**counts,**feasible,**cmp))
    write("step_summary.csv",steps)
    return dict(directions=len(ds),common_steps=len(cs),linearity=len(ls),old_replays=len(gaps),
             maximum_gaps_pp=agg(gaps,["gap_r_pp","gap_e_pp"],max),
             maximum_defects=agg(ls,["zero_norm","real_linearity_defect","split_defect","skip_defect",
                                      "independent_matvec_gap","ref_ru","ref_rq"],max),
             after_one_jacobi=agg([r for r in ls if r["prior_jac"]=="1"],
                              ["phase_defect","q_to_u_fraction","u_to_q_fraction"]))
def fg_stats():
    data=read(OUT/"fgmres.csv")+read(OUT/"fg_extra.csv")
    assert len(data)==len({(r["case"],r["method"]) for r in data})==264
    gaps=[]
    for r in data:
        true=max(float(r["independent_ru"]),float(r["independent_rq"]))
        assert math.isfinite(true) and (true<=.003)==(r["passed"]=="True")
        assert r["passed"]=="True" or int(r["steps"])==480
        assert int(r["fine_mv"])==3*int(r["steps"])+1+len(json.loads(r["trace"]))
        for k in ["ru","rq"]:gaps.append(abs(float(r[k])-float(r["independent_"+k])))
    assert max(gaps)<2e-10
    paired=[]
    previous=[]
    for g in GROUPS:
        d=pick(data,g)
        full={r["case"]:r for r in d if r["method"]=="full"}
        assert len(full)==(24 if g=="ALL" else 12)
        if g=="ALL":
            for case,r in full.items():
                rows=[z for z in read(HC/"matched"/("s1_"+case+".csv")) if z["tag"]=="hybrid_loop"]
                assert len(rows)==3
                gpu=med([int(z["k"]) for z in rows])
                previous.append(dict(case=case,cpu=int(r["steps"]),gpu=gpu,gap=int(r["steps"])-gpu))
        for k in sorted({r["method"] for r in d}):
            group=[r for r in d if r["method"]==k]
            passed=[r for r in group if r["passed"]=="True"]
            pairs=[(int(full[r["case"]]["steps"]),int(r["steps"])) for r in passed]
            paired.append(dict(group=g,method=k,n=len(group),passed=len(passed),
               steps_spent=med(int(r["steps"]) for r in group),
               steps_to_target=med([q for p,q in pairs]) if pairs else "",
               paired_step_ratio=med([q/p for p,q in pairs]) if pairs else "",
               full_fewer=sum(p<q for p,q in pairs),tie=sum(p==q for p,q in pairs),
               full_more=sum(p>q for p,q in pairs),
               **agg(group,["fine_mv","model_calls","independent_ru","independent_rq","u_err_pct","q_err_pct"])))
    write("fg_summary.csv",paired)
    write("fg_replay.csv",previous)
    return dict(records=len(data),passed=sum(r["passed"]=="True" for r in data),
                max_integration_gap=max(gaps),old_loop_steps_equal=sum(p["gap"]==0 for p in previous),
                max_step_gap=max(abs(p["gap"]) for p in previous))
def inputs():
    inputs=[ROOT/"realistic_3d/results/realistic_3d_checkpoints.pt",HC/"biot_don.pt",HC/"matched/skipdon.pt",
            HC/"directions.csv", HC/"don.py",ROOT/"ncs_neuron/double_check.py"]
    inputs.extend(sorted((ROOT/"looped_mpm").glob("*.py")))
    inputs.extend([ROOT/"realistic_3d"/(f+".py") for f in
                   ("__init__","realistic_mpm_3d","realistic_models_3d","realistic_time_mpm_3d")])
    for i in range(2026121200,2026121224):
        inputs.extend([ROOT/f"ncs_validation/holdout/raw/{i}.npz",ROOT/f"ablation_4/biot/refs/{i}.npz",
                       HC/f"matched/s1_{i}.csv"])
    hashes=[]
    for p in inputs:
        with p.open("rb") as f:hashes.append(dict(path=p.relative_to(ROOT).as_posix(),
                                        sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    write("inputs_sha256.csv",hashes)
    return len(hashes)

def budget_stats():
    data=read(OUT/"budget.csv")
    assert len(data)==len({(r["case"],r["method"]) for r in data})==120
    for r in data:
        assert int(r["steps"])==16 and int(r["fine_mv"])==50 and len(json.loads(r["trace"]))==1
        assert all(abs(float(r[k])-float(r["independent_"+k]))<2e-10 for k in ["ru","rq"])
        r["weighted_r"]=math.hypot(float(r["independent_ru"]),float(r["independent_rq"]))
        r["weighted_e_pct"]=math.hypot(float(r["u_err_pct"]),float(r["q_err_pct"]))
        assert (max(float(r["independent_ru"]),float(r["independent_rq"]))<=.003)==(r["at_003"]=="True")
    summary=[]
    fields=("independent_ru","independent_rq","u_err_pct","q_err_pct","weighted_r","weighted_e_pct")
    for g in GROUPS:
        d=pick(data,g)
        full={r["case"]:r for r in d if r["method"]=="full"}
        for k in sorted({r["method"] for r in d}):
            rows=[r for r in d if r["method"]==k]
            less={"full_smaller_"+f:sum(float(full[r["case"]][f])<float(r[f]) for r in rows)
                  for f in fields}
            ratio={"ratio_to_full_"+f:med(float(r[f])/float(full[r["case"]][f]) for r in rows)
                  for f in fields}
            summary.append(dict(group=g,method=k,n=len(rows),at_003=sum(r["at_003"]=="True" for r in rows),
                     **agg(rows,fields),**less,**ratio))
    write("budget_summary.csv",summary)
    return len(data)

if __name__=="__main__":
    info=dict(python=sys.version,platform=platform.platform(),packages={k:version(k) for k in ("numpy","scipy","torch")})
    info["one_step"]=direction_stats()
    print(info["one_step"])
    if "--directions-only" not in sys.argv:
        info["fgmres"]=fg_stats()
        info["fixed_budget"]=budget_stats()
        info["input_count"]=inputs()
        (OUT/"verification.json").write_text(json.dumps(info,indent=2),encoding="utf8")
        print(info["fgmres"])
