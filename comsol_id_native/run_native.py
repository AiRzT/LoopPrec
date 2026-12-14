"""Rebuild only the Trench3D_ID_Oblique native COMSOL model. No Looped or H8 data."""
import argparse, csv, json, time, re, hashlib, subprocess, shutil, os
from pathlib import Path
import numpy as np
import psutil
ROOT=Path(__file__).resolve().parent
ORIG=ROOT.parent/"realistic_3d/comsol_verification"
W=ROOT/"work"
BIN=Path(os.environ.get("COMSOL_BIN", "C:/Program Files/COMSOL/COMSOL64/Multiphysics/bin/win64"))
NAME="NativeTrench"
def decode(data):
    for enc in ("utf-8-sig","gb18030"):
        try:return data.decode(enc)
        except UnicodeDecodeError:pass
    return data.decode("utf8",errors="replace")

def sha(file):
    with file.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def prepare():
    for d in ("raw","logs","models","tmp","prefs","inputs"):(W/d).mkdir(exist_ok=True,parents=True)
    meta=json.loads((ORIG/"comsol_mesh_sensitivity.json").read_text())
    for f in ("cases_manifest.json","log10k_trench_id.txt","eval_grid.npz"):
        assert sha(ORIG/f)==meta["inputs_sha256"][f]
        shutil.copyfile(ORIG/f,ROOT/f)
    case=next(c for c in json.loads((ROOT/"cases_manifest.json").read_text())["cases"] if c["case_id"]=="Trench3D_ID_Oblique")
    (W/"inputs/id.properties").write_text("".join(f"{k}={v}\n" for k,v in case.items()),encoding="ascii")
    xyz=np.fromfile(ORIG/"work/inputs/id.xyz",dtype=">f8").reshape(-1,3)
    assert xyz.shape==(6048+576,3)
    a,y=np.meshgrid(np.arange(512)*2*np.pi/512,np.linspace(-.42*case["ly"],.42*case["ly"],65))
    r=case["pipe_radius"]+.0001
    extra=np.column_stack(((case["xc"]-r*np.cos(a)).ravel(),y.ravel(),(case["zc"]+r*np.sin(a)).ravel()))
    np.vstack((xyz,extra)).astype(">f8").tofile(W/"inputs/id.xyz")
    # Private preferences for this COMSOL Java batch job. The desktop profile is untouched.
    if not (W/"prefs/comsol.prefs").exists():
        (W/"prefs/comsol.prefs").write_text("security.external.filepermission=full\n",encoding="ascii")

def parse(tag):
    prog=decode((W/f"logs/{tag}.progress.log").read_bytes())
    stdout=decode((W/f"logs/{tag}.stdout.log").read_bytes())
    assert "SUITE_COMPLETE" in stdout and f"ACTIVE_COUPLING id {tag} true" in stdout
    assert "6.4.0.293" in prog
    dofs=re.findall(r"(?:求解的自由度数[：:]|Number of degrees of freedom solved for:\s*)(\d+)",prog)
    assert len(dofs)==1,dofs
    def line(k):return next(s.split()[3:] for s in stdout.splitlines() if s.startswith(f"{k} id {tag} "))
    elements,nall,mesh,solve,export=line("TIMING_ROW")
    grav,mob,stor,weak=map(float,line("DARCY_CHECK"))
    fixed=float(line("PIPE_TRACE_MAX_M")[0])
    assert fixed<1e-11 and weak<1e-8 and abs(grav-9.81)<1e-10 and mob<1e-10 and stor<1e-12
    assert int(nall)==int(dofs[0])+1
    raw=W/f"raw/id_{tag}.bin"
    a=np.fromfile(raw,dtype=">c16").reshape(4,-1)
    assert a.shape==(4,6048+576+512*65) and np.isfinite(a).all()
    model=W/f"models/Trench_{tag}.mph"
    assert model.stat().st_size>100000
    return dict(tier=tag,dof=int(dofs[0]),elements=int(elements),solve_s=float(solve),weak_residual=weak,
                pipe_max_m=fixed,stored_length=int(nall),mesh_s=float(mesh),sample_s=float(export),
                raw_sha256=sha(raw),mph_sha256=sha(model))

def run(tag,threads):
    (W/"job.properties").write_text(f"root={ROOT.as_posix()}\ncases=id\ntiers={tag}\n",encoding="utf8")
    progress=W/f"logs/{tag}.progress.log"
    stdout=W/f"logs/{tag}.stdout.log"
    if (W/f"models/Trench_{tag}.mph").exists():raise FileExistsError(tag)
    args=[BIN/"comsolbatch.exe","-inputfile",ROOT/f"{NAME}.class","-prefsdir",W/"prefs","-tmpdir",
          W/"tmp","-np",str(threads),"-nosave","-batchlog",progress]
    s=time.monotonic()
    samples=[]
    print("Starting native COMSOL",tag,threads,"threads",flush=True)
    with stdout.open("wb") as log:
        proc=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        launcher=psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                group=[launcher]+launcher.children(recursive=True)
                rss=sum(t.memory_info().rss for t in group if t.is_running())/2**30
                avail=psutil.virtual_memory().available/2**30
                samples.append([round(time.monotonic()-s,2),round(rss,3),round(avail,3)])
                if avail<6 and rss>40:
                    for child in group[::-1]:
                        if child.is_running():child.terminate()
                    raise MemoryError(f"Stopped this batch to avoid exhausting host RAM {samples[-1]}")
            except psutil.NoSuchProcess:pass
            time.sleep(1)
    (W/f"logs/{tag}.resource.json").write_text(json.dumps(dict(elapsed_rssGiB_availableGiB=samples),indent=1))
    if proc.returncode or "SUITE_COMPLETE" not in decode(stdout.read_bytes()):
        print(decode(stdout.read_bytes())[-2000:]); print(decode(progress.read_bytes())[-1800:] if progress.exists() else "")
        raise RuntimeError(f"COMSOL batch failed {tag}: {proc.returncode}")
    row=parse(tag)
    print(row,"peak RSS in GiB",max(x[1] for x in samples),flush=True)
    return row

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("tags",nargs="+")
    ap.add_argument("--threads",type=int,default=12)
    ap.add_argument("--compile",action="store_true")
    ap.add_argument("--parse",action="store_true")
    opt=ap.parse_args()
    prepare()
    if opt.compile or not (ROOT/f"{NAME}.class").exists():
        got=subprocess.run([BIN/"comsolcompile.exe",ROOT/f"{NAME}.java"],cwd=ROOT,capture_output=True)
        msg=decode(got.stdout+got.stderr)
        (W/"logs/compile.log").write_text(msg,encoding="utf8")
        if got.returncode or "ERROR" in msg or not (ROOT/f"{NAME}.class").exists():raise RuntimeError(msg)
    for tag in opt.tags:
        row=parse(tag) if opt.parse else run(tag,opt.threads)
        path=ROOT/"native.csv"
        prev=list(csv.DictReader(path.open(encoding="utf8"))) if path.exists() else []
        with path.open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            writer.writerows([x for x in prev if x["tier"]!=tag]+[row])
