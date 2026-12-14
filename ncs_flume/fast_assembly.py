"""Fixed-grid CPU assembly for the implicit time experiments.

Builds fast_assembly.cpp once per process in a private temporary directory.
Set NCS_ASSEMBLY_THREADS=4 or 6 before import. No compiler fast math.
"""
import atexit
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import scipy.sparse as sp


_THREADS = int(os.environ.get("NCS_ASSEMBLY_THREADS", "4"))
if _THREADS < 1:
    raise ValueError("NCS_ASSEMBLY_THREADS must be positive")


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).resolve().with_suffix(".cpp")
    folder = tempfile.TemporaryDirectory(prefix="flume_assembly_")
    if os.name == "nt":
        import _ctypes
        env = os.environ.copy()
        compiler = shutil.which("cl.exe")
        if not compiler:
            script = next(Path(os.environ["ProgramFiles"]).glob(
                "Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat"))
            lines = subprocess.check_output(
                f'cmd.exe /d /s /c "call "{script}" >nul && set"',
                text=True, errors="replace").splitlines()
            env = dict(s.split("=", 1) for s in lines if "=" in s and not s.startswith("="))
            compiler = shutil.which("cl.exe", path=env.get("Path", env.get("PATH")))
        target = Path(folder.name)/"assembly.dll"
        cmd = [compiler, "/nologo", "/O2", "/openmp", "/fp:precise", "/LD",
               "/std:c++17", str(source), "/Fe:"+str(target)]
    else:
        target = Path(folder.name)/"assembly.so"
        env = None
        cmd = [os.environ.get("CXX", "g++"), "-O3", "-march=native", "-std=c++17",
               "-ffp-contract=off", "-shared", "-fPIC", "-fopenmp", str(source), "-o", str(target)]
    subprocess.run(cmd, cwd=folder.name, env=env, check=True)
    lib = ct.CDLL(str(target))
    if os.name == "nt":
        # The OpenMP runtime owns a worker pool that outlives this temporary DLL.
        # Keep its reference until process exit when unloading the kernels.
        lib._openmp = ct.WinDLL("vcomp140.dll")
        atexit.register(folder.cleanup)
        atexit.register(_ctypes.FreeLibrary, lib._handle)
    else:
        folder.cleanup()
    i = ct.c_int
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    d, ix, node = map(array, (np.float64, np.int32, np.int64))
    lib.elastic.argtypes = [i, i, i, ix, ix] + [d]*10
    lib.pack.argtypes = [i, i, i, ix, ix, ix] + [d]*5
    lib.g2p.argtypes = [i, i, node] + [d]*12
    lib.elastic.restype = lib.pack.restype = lib.g2p.restype = None
    return lib


class Assembler:
    """Reuse ElasticUpdate's six particle operators and each BDF stage's CSR pattern."""
    def __init__(self, system):
        self.lib = _library()
        self.system = system
        self.C = system.C.sorted_indices()
        self.stages = {}
        self.update = e = system.update
        self.op = e.weights[0]
        self.weights = tuple(w.data for w in e.weights)
        self.values = np.empty((6, e.penalty.size))
        self.previous = None

    def _stage(self, a):
        if a not in self.stages:
            e = self.update
            _, Q, B = self.system.stages_for(a)
            zero = sp.csr_matrix((np.zeros(e.cols.size), e.cols, e.ptr), shape=e.shape)
            A = sp.bmat([[zero, self.C], [B, Q]], format="csr")
            A.sort_indices()
            if not np.array_equal(A.indptr[:e.ptr.size], e.ptr + self.C.indptr):
                raise ValueError("Unexpected displacement CSR layout")
            self.stages[a] = (A.indptr, A.indices, A.data[A.indptr[e.shape[0]]:].copy())
        return self.stages[a]

    def __call__(self, g_use, a):
        e, lib = self.update, self.lib
        x = np.ascontiguousarray(g_use[self.system.active], dtype=np.float64)
        if x.shape != (e.nactive,):
            raise ValueError("Expected one shear modulus ratio per particle")
        prev = self.previous
        if prev is None or not np.array_equal(x, prev):
            lib.elastic(_THREADS, e.penalty.size, int(prev is not None),
                        self.op.indptr, self.op.indices, x, x if prev is None else prev,
                        e.penalty, *self.weights, self.values)
            self.previous = x
        ptr, col, tail = self._stage(a)
        ud, ad = np.empty(e.cols.size), np.empty(col.size)
        lib.pack(_THREADS, e.shape[0], tail.size, e.ptr, ptr, e.slots, self.values,
                 self.C.data, tail, ud, ad)
        U = sp.csr_matrix((ud, e.cols, e.ptr), shape=e.shape, copy=False)
        A = sp.csr_matrix((ad, col, ptr), shape=(ptr.size-1,)*2, copy=False)
        A.has_sorted_indices = U.has_sorted_indices = True
        return U, A


def kinematics(geom, u, v, w, q, g_use):
    """Gather nodal states and compute q, volume strain and deviatoric stress."""
    n = geom.n_mp
    conn = np.ascontiguousarray(geom.conn, dtype=np.int64)
    basis = tuple(np.ascontiguousarray(a, dtype=np.float64)
                  for a in (geom.N, geom.dN_dx, geom.dN_dy, geom.dN_dz))
    state = tuple(np.ascontiguousarray(a, dtype=np.float64) for a in (u,v,w,q))
    g = np.ascontiguousarray(g_use, dtype=np.float64)
    if (any(a.shape != (n,8) for a in (conn, *basis)) or g.shape != (n,)
            or any(a.size != geom.n_nodes for a in state)):
        raise ValueError("Expected eight-node particles and full nodal fields")
    outputs = (np.empty(n), np.empty(n), np.empty(n))
    _library().g2p(_THREADS, n, conn, *basis, *state, g, *outputs)
    return outputs
