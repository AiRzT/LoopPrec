"""Prepare independent inputs and run one native COMSOL batch job per mesh."""
import argparse
import os
import json
from pathlib import Path
import subprocess
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
BIN = Path(os.environ.get("COMSOL_BIN", r"C:\Program Files\COMSOL\COMSOL64\Multiphysics\bin\win64"))
RESULTS = ROOT.parent / "results"
ARCHIVES = ["zhai2018_mpm_and_zeroshot.npz", "phaseB_liquefaction_mpm_and_zeroshot.npz"]
CASES = {c["case_id"]: c for m in ["zhai2018", "liquefaction"]
         for c in json.loads((ROOT / (m + "_manifest.json")).read_text())["cases"]}
MESH = {"Zhai": ((.14,.022,.065),(.095,.015,.044)),
        "Sumer": ((.055,.014,.032),(.038,.0095,.022)),
        "Sassa": ((1.25,0,.65),(.85,0,.45))}

def inputs(case):
    name = case["case_id"]
    transient = "steps_per_wave" in case
    with np.load(RESULTS / ARCHIVES[int(transient)]) as archive:
        z,y,x = np.meshgrid(*(archive[name+"_"+d+"_nodes"] for d in "zyx"), indexing="ij")
        mask = (x-case["xc"])**2+(z-case["zc"])**2 >= case["pipe_radius"]**2
        coords = np.column_stack((x[mask],y[mask],z[mask]))
        cfg = {k:v for k,v in case.items() if not isinstance(v,list)}
        if transient:
            times = archive[name+"_times"]
            sub = archive[name+"_times_sub"]
            indices = np.searchsorted(times, sub)
            assert np.array_equal(times[indices], sub)
            cfg.update(regime="time", kx=case["kw"],ky=0, period_s=case["period"],
                       G0_pa=case["G0"],storage_pa_inv=case["storage"],
                       times=" ".join(map(lambda t: format(float(t),".17g"),times)),
                       indices=" ".join(str(i+1) for i in indices),nt=len(times),nsub=len(sub))
    return cfg,coords,mask

def probes(c):
    name=c["case_id"]
    if name.startswith("Zhai"):
        r=c["pipe_radius"]+.0001
        return [(c["xc"]+dx,0,c["zc"]+dz) for dx,dz in [(-r,0),(0,r),(r,0),(0,-r)]]
    if name.startswith("Sumer"):
        return [(0,0,.0448),(-.225,0,.045)]
    return [(0,0,z) for z in ((4.5,3,.45) if "P5" in name else (4.25,2.75,.5))]

def run(name,tier,scale,cores,label,sweep):
    c=CASES[name]
    cfg,coords,_=inputs(c)
    # The archived Sumer FE jobs used 12 steps per wave and stored half-wave
    # snapshots. Keep those 169 probe times distinct from the 16-step MPM grid.
    if name == "Sumer2006_Test10_Exp":
        schedule = json.loads((ROOT / "sumer_comsol_time.json").read_text())
        assert int(cfg["nsub"]) == schedule["nsub"]
        cfg.update(schedule)
    path=WORK/(name+"_"+(label or tier))
    path.mkdir(parents=True,exist_ok=True)
    (path/"wall_seconds.txt").unlink(missing_ok=True)
    prefs=path/"prefs"
    prefs.mkdir(exist_ok=True)
    (path/"tmp").mkdir(exist_ok=True)
    (prefs/"comsol.prefs").write_text("security.external.filepermission=full\n")
    family=next(k for k in MESH if name.startswith(k))
    bulk,wall,top=np.asarray(MESH[family][tier=="fine"])*scale
    cfg.update(bulk=bulk,wall=wall,top=top,has_pipe=str(c.get("has_pipe",True)).lower(),
               tier=label or tier,root=ROOT.as_posix())
    if sweep:
        cfg.update(zip(("sweep_nx","sweep_ny","sweep_nz"),sweep,strict=True))
    (path/"job.properties").write_text("".join(f"{k}={v}\n" for k,v in cfg.items()), encoding="utf8")
    coords.astype(">f8").tofile(path/"nodes.xyz")
    np.asarray(probes(c),dtype=">f8").tofile(path/"probes.xyz")
    cmd=[BIN/"comsolbatch.exe","-inputfile",ROOT/"LiteratureBiot.class","-prefsdir",prefs,
         "-tmpdir",path/"tmp","-np",str(cores),"-nosave","-batchlog",path/"batch.log"]
    start=time.perf_counter()
    with (path/"stdout.log").open("wb") as fh:
        r=subprocess.run(cmd,cwd=path,stdout=fh,stderr=subprocess.STDOUT)
    elapsed=time.perf_counter()-start
    output=(path/"stdout.log").read_bytes()
    if r.returncode or b"SUITE_COMPLETE" not in output:
        raise RuntimeError(f"Native job failed: {path}")
    (path/"wall_seconds.txt").write_text(str(elapsed))
    print(name,tier,elapsed,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--compile",action="store_true",help="compile the suite with the installed COMSOL compiler before running")
    p.add_argument("--cases",nargs="+",choices=CASES,default=list(CASES))
    p.add_argument("--tiers",nargs="+",choices=["medium","fine"],default=["medium","fine"])
    p.add_argument("--scale",type=float,default=1.)
    p.add_argument("--label")
    p.add_argument("--sweep",nargs=3,type=int,metavar=("NX","NY","NZ"),help="span-aligned supplemental mesh, converted to tetrahedra")
    p.add_argument("--cores",type=int,default=6)
    args=p.parse_args()
    if args.compile or not (ROOT/"LiteratureBiot.class").exists():
        WORK.mkdir(exist_ok=True)
        compiled=subprocess.run([BIN/"comsolcompile.exe",ROOT/"LiteratureBiot.java"],cwd=ROOT,capture_output=True)
        compiler_log=compiled.stdout+compiled.stderr
        (WORK/"compile.log").write_bytes(compiler_log)
        if compiled.returncode or b"ERROR" in compiler_log.upper() or not (ROOT/"LiteratureBiot.class").is_file():
            raise RuntimeError("Native compiler failed. See work/compile.log")
    for name in args.cases:
        for tier in args.tiers:
            run(name,tier,args.scale,args.cores,args.label,args.sweep)
