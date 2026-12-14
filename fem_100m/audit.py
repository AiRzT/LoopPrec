"""Independent CPU residual check for the extruded body-fitted H8 benchmark.

Run python -B fem_100m/audit.py LEVEL FIELD.npy [--out audit.json].
Output norms use all free equations and the Dirichlet-eliminated RHS.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

if __package__:
    from .mesh import make, load_case
else:
    from mesh import make, load_case

HERE = Path(__file__).resolve().parent
SRC = HERE / "audit.cpp"
BUILD = HERE / "audit_build"
INPUT = HERE.parent / "realistic_3d" / "comsol_verification"


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8388608), b""):
            h.update(block)
    return h.hexdigest()


def kernel():
    BUILD.mkdir(exist_ok=True)
    windows = os.name == "nt"
    name = "audit_" + digest(SRC)[:12] + (".dll" if windows else ".so")
    lib = BUILD / name
    if not lib.exists():
        if windows:
            cmd = BUILD / "compile.cmd"
            cmd.write_text(
                '@echo off\nsetlocal\nset "TMP=%CD%"\nset "TEMP=%CD%"\n'
                'if not defined VCToolsInstallDir call "%ProgramFiles%\\Microsoft Visual Studio'
                '\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"\n'
                'if errorlevel 1 exit /b 1\n'
                'cl /nologo /EHsc /std:c++17 /O2 /openmp /LD ..\\audit.cpp '
                f'/link /EXPORT:fem_audit /OUT:{name}\n', encoding="ascii")
            args = ["cmd.exe", "/d", "/c", "compile.cmd"]
        else:
            args = ["g++", "-std=c++17", "-fopenmp", "-O3", "-fPIC", "-shared",
                    str(SRC), "-o", name]
        build = subprocess.run(args, cwd=BUILD, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
        if build.returncode:
            raise RuntimeError(build.stdout.decode(errors="replace"))
    fn = ct.CDLL(str(lib)).fem_audit
    fn.argtypes = [ct.c_int]*7 + [ct.c_void_p]*11
    fn.restype = ct.c_int
    return fn


def material(c):
    lines = (INPUT / c["log10k_grid_file"]).read_text(encoding="utf8").splitlines()
    start = lines.index("% Grid")+1
    axes = [np.fromstring(line, sep=" ") for line in lines[start:start+3]]
    data = np.fromstring(" ".join(lines[lines.index("% Data")+1:]), sep=" ")
    if data.size != np.prod([len(a) for a in axes]):
        raise ValueError("Incorrect conductivity size")
    return axes, data


def integrate(grid, c, field, threads):
    p = np.require(grid["p"], dtype=np.float64, requirements=["C"])
    q = np.require(grid["quad"], dtype=np.int32, requirements=["C"])
    y = np.require(grid["y"], dtype=np.float64, requirements=["C"])
    if field.shape != (4,len(p),len(y)) or field.dtype != np.complex128:
        raise ValueError(f"Expected complex128 (4, {len(p)}, {len(y)})")
    if not field.flags.c_contiguous:
        field = np.ascontiguousarray(field)
    axes, values = material(c)
    lam = 2*c["nu"]/(1-2*c["nu"])
    omega = 2*np.pi/c["period_s"]
    params = np.array([lam, c["G0_pa"]*c["storage_pa_inv"],
                       c["G0_pa"]/(omega*c["gamma_w"]), c["kx"], c["ky"], c["hs"]])
    r, lift = np.zeros_like(field), np.zeros_like(field)
    ptr = [a.ctypes.data for a in [p, q, y, params, *axes, values, field, r, lift]]
    status = kernel()(len(p),len(q),len(y),threads,*map(len,axes),*ptr)
    if status:
        raise ValueError(f"Mesh coloring or quadrature Jacobian failed ({status})")
    return r, lift


def measure(grid, c, field, r, lift):
    x, z = grid["p"].T
    y = grid["y"]
    pipe = np.abs(np.hypot(x-c["xc"], z-c["zc"])-c["pipe_radius"]) < 1.e-11
    np.testing.assert_array_equal(pipe, grid["wall"])
    top = np.abs(z-c["hs"]) < 1.e-11
    mud = np.exp(-1j*(c["kx"]*x[top,None]+c["ky"]*y[None,:]))
    base = (np.abs(z) < 1.e-11) | pipe
    sides = np.abs(np.abs(x)-c["lx"]/2) < 1.e-11
    rows = (base | sides, base, base, top)
    per = []
    for d, fixed in enumerate(rows):
        delta = field[d,fixed]
        if d == 3:
            delta -= mud
        fixed_max = float(np.abs(delta).max())
        r[d,fixed] = lift[d,fixed] = 0.
        count = int((~fixed).sum())*(len(y)-2 if d==1 else len(y))
        if d == 1:
            fixed_max = max(fixed_max, float(np.abs(field[d,:,[0,-1]]).max()))
            r[d,:,[0,-1]] = lift[d,:,[0,-1]] = 0.
        def sqnorm(a):
            return float(np.sum(np.square(a[d].view(np.float64))))
        per.append((count,sqnorm(r),sqnorm(lift),fixed_max))
    if not np.all(np.isfinite(per)):
        raise FloatingPointError("Nonfinite field or product")
    count, residual, rhs, boundary = np.array(per).T
    abs_u, abs_q = np.sqrt([residual[:3].sum(),residual[3]])
    rhs_u, rhs_q = np.sqrt([rhs[:3].sum(),rhs[3]])
    return dict(dof=int(count.sum()), dof_uvwp=count.astype(int).tolist(),
                nodes=int(field[0].size), elements=len(grid["quad"])*(len(y)-1),
                fixed_max=float(boundary.max()), abs_u=abs_u, abs_q=abs_q,
                rhs_u=rhs_u, rhs_q=rhs_q, rel_u=abs_u/rhs_u, rel_q=abs_q/rhs_q)


def audit(level, path, threads=14):
    grid, c = make(level), load_case()
    source = Path(path)
    field = np.load(source, allow_pickle=False, mmap_mode="r")
    kernel()
    start = time.perf_counter()
    r, lift = integrate(grid, c, field, threads)
    result = measure(grid, c, field, r, lift)
    result.update(cpu_seconds=time.perf_counter()-start, threads=threads,
                  case=c["case_id"], level=level, field_sha256=digest(source),
                  material_sha256=digest(INPUT/c["log10k_grid_file"]),
                  mesh_sha256=digest(HERE/"mesh.py"), audit_cpp_sha256=digest(SRC))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", type=int)
    parser.add_argument("field", type=Path)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.level, args.field, args.threads)
    text = json.dumps(result, allow_nan=False, indent=2)
    if args.out:
        args.out.write_text(text+"\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
