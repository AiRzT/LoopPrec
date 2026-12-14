"""Independent OpenMP check of a full complex128 harmonic Biot field on Linux."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    src = Path(__file__).resolve().with_suffix(".cpp")
    with TemporaryDirectory(prefix="biot-cpu-") as d:
        obj = Path(d)/"check.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-march=native", "-fopenmp",
                        "-shared", "-fPIC", str(src), "-o", str(obj)], check=True)
        fn = ct.CDLL(str(obj)).biot_check
    # The loaded library remains mapped after unlinking its temporary file.
    def pointer(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
    real, complex_, integer, mask = map(pointer, (np.float64, np.complex128, np.int64, np.bool_))
    fn.argtypes = ([ct.c_int]*4 + [ct.c_int64] + [ct.c_double]*3 +
                   [real]*5 + [complex_]*3 + [integer, real, real] +
                   [mask]*4 + [complex_, complex_, real])
    fn.restype = None
    return fn


def check(cfg, axes, info, solution, threads=4):
    """Check the physical equations in double precision, including the exact lift.

    Supply the complete field in [4, nz, ny, nx] order with prescribed entries.
    Inputs are the physical node axes and the original float64 integration data.
    Extra workspace is one nodal field and two nodal planes, independent of the
    number of OpenMP threads. Grid connectivity is implicit.
    """
    nx, ny, nz = int(cfg.nx_node), int(cfg.ny_node), int(cfg.nz_node)
    if cfg.n_sub != 2 or min(nx, ny, nz) < 2 or not 1 <= int(threads) <= 1024:
        raise ValueError("Expected 2x2x2 particles, nonempty cells and positive threads")
    n = nx*ny*nz
    count = 8*(nx-1)*(ny-1)*(nz-1)
    coords = tuple(np.ascontiguousarray(a, np.float64) for a in axes)
    if len(coords) != 3 or any(a.shape != (size,) or not np.all(np.diff(a) > 0)
                               for a, size in zip(coords, (nx, ny, nz))):
        raise ValueError("Expected ascending physical x, y and z node coordinates")
    field = np.asarray(solution)
    if field.shape != (4, nz, ny, nx) or field.dtype != np.complex128:
        raise ValueError("Expected the complete complex128 solution in [4, nz, ny, nx] order")

    def array(key, size, dtype=np.float64):
        a = np.ascontiguousarray(info[key], dtype=dtype)
        if a.size != size:
            raise ValueError(f"Unexpected {key} size {a.size}, expected {size}")
        return a

    npen = np.size(info["pen_w"])
    pen = array("pen_conn", 8*npen, np.int64)
    if npen and (pen.min() < 0 or pen.max() >= n):
        raise IndexError("Cylinder connectivity outside the physical grid")
    masks = [array(key, n, np.bool_) for key in ("u_free", "v_free", "w_free", "flu_free")]
    product = np.zeros((4,n), np.complex128)
    lift = np.zeros((4,2,ny,nx), np.complex128)
    result = np.empty(6, np.float64)
    _kernel()(nx, ny, nz, int(threads), npen, cfg.lam_star, float(info["mp_num"]),
              float(info["me_num"]), *coords, array("vol_mp", count), array("kr_mp", count),
              np.ascontiguousarray(field), array("q_dirichlet", n, np.complex128),
              array("fw_top", n, np.complex128), pen, array("pen_N", 8*npen),
              array("pen_w", npen), *masks, product, lift, result)
    ru, rq, bu, bq, fixed, bad = map(float, result)
    if not np.isfinite(result).all() or min(bu, bq) <= 0:
        raise ArithmeticError(f"Invalid residual or lifted load norms {result}")
    if bad or fixed:
        raise ValueError(f"Invalid prescribed values or lift support, fixed error {fixed}")
    return dict(fp64_u=ru/bu, fp64_q=rq/bq, bu_norm=bu, bq_norm=bq,
                abs_u=ru, abs_q=rq, fixed_max=fixed, threads=int(threads))
