"""One free/free H8 CSR block at a time on a retained ncs_lbr Grid.

Only the scalar matrix has a global stencil. No particle connectivity or
element matrices are expanded across the mesh. The C++ kernel writes into
the final SciPy arrays, including the original structurally present zeros.
"""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix


_KEYS = ("u_free", "v_free", "w_free", "flu_free")
_LIMIT = np.iinfo(np.int32).max


@lru_cache(maxsize=1)
def _kernel():
    with TemporaryDirectory(prefix="amg_h8_") as d:
        lib = str(Path(d) / "fine.so")
        src = str(Path(__file__).resolve().with_suffix(".cpp"))
        subprocess.run(["g++", "-std=c++14", "-O3", "-ffp-contract=off",
                        "-fopenmp", "-fPIC", "-shared", src, "-o", lib], check=True)
        # The mapped library remains loaded after unlink on Linux.
        f = ct.CDLL(lib).assemble_component
    f.argtypes = [ct.c_int]*7 + [ct.c_double]*2 + [ct.POINTER(ct.c_void_p)]
    f.restype = ct.c_int
    return f


def _tables(i, j):
    nodes = np.arange(8)
    factors = [np.where((nodes[:, None] ^ nodes) & (1 << k), .25, .75)
               for k in range(3)]
    N = np.prod(factors, axis=0)
    G = [N / f * (2*((nodes >> k) & 1)-1) for k, f in enumerate(factors)]
    if i != j:
        pairs = [(G[i], G[j]), (G[j], G[i])]
    else:
        pairs = [(x, x) for x in G]
        if i == 3:
            pairs.append((N, N))
    # term, test corner, particle (8 means sum), trial corner
    t = np.empty((len(pairs), 8, 9, 8))
    for k, (left, right) in enumerate(pairs):
        local = left[:, :, None] * right[:, None, :]
        t[k, :, :8, :] = local.transpose(1, 0, 2)
        t[k, :, 8, :] = local.sum(axis=0)
    return t


def _pattern(row, col):
    """Row counts and free column numbers padded with a one-node halo."""
    n = row.size
    nrow, ncol = int(row.sum()), int(col.sum())
    if n * 27 > _LIMIT:
        raise OverflowError("Grid exceeds the scalar int32 stencil bound")
    padded = np.pad(col, 1, constant_values=False)
    counts = np.zeros(row.shape, dtype=np.uint8)
    nz, ny, nx = row.shape
    for z, y, x in np.ndindex(3, 3, 3):
        counts += padded[z:z+nz, y:y+ny, x:x+nx]
    ptr = np.empty(nrow + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(counts[row], dtype=np.int32, out=ptr[1:])
    ids = np.cumsum(padded, dtype=np.int32)
    ids -= 1
    ids[~padded.ravel()] = -1
    rows = np.cumsum(row, dtype=np.int32)
    rows -= 1
    rows[~row.ravel()] = -1
    return ptr, rows, ids, (nrow, ncol)


def _penalty(info, n):
    """Group incident surface points by node, preserving np.add.at order."""
    conn = np.asarray(info["pen_conn"]).reshape(-1)
    weights = np.ascontiguousarray(info["pen_w"], dtype=np.float64)
    shape = np.ascontiguousarray(info["pen_N"], dtype=np.float64)
    if conn.size != weights.size*8 or conn.size != shape.size or conn.size > _LIMIT:
        raise ValueError("Invalid surface quadrature")
    if conn.size and (conn.min() < 0 or conn.max() >= n):
        raise IndexError("Surface quadrature references a missing node")
    order = np.argsort(conn, kind="stable").astype(np.int32)
    ptr = np.empty(n+1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(np.bincount(conn, minlength=n), dtype=np.int32, out=ptr[1:])
    return ptr, order, shape, weights


def component(g, i, j, real_sum=False):
    """Return Kuu[i,j], Sfs (3,3), or Re(Sfs)+Im(Sfs) for scalar SA.

    Rows and columns follow the flattened (z,y,x) masks in g.info. Supply
    0 <= i <= j < 3 for elasticity and transpose for the lower triangle.
    """
    if not (0 <= i <= j < 3 or i == j == 3) or (real_sum and i != 3):
        raise ValueError("Expected an upper elasticity block or pressure (3,3)")
    if g.info is None or g.cfg.n_sub != 2:
        raise ValueError("Expected Grid(..., keep=True) with 2x2x2 particles")
    info = g.info
    nx, ny, nz = dims = tuple(map(len, g.axes))
    if min(dims) < 2:
        raise ValueError("All three axes need at least two nodes")
    def mask(k):
        return np.asarray(info[_KEYS[k]], dtype=bool).reshape(nz, ny, nx)

    kernel = _kernel()
    mode = (3 if real_sum else 2) if i == 3 else int(i != j)
    threads = max(1, min(5, int(os.getenv("NCS_AMG_THREADS", "3"))))
    ptr, rows, cols, shape = _pattern(mask(i), mask(j))
    h = [np.ascontiguousarray((-.5625/np.diff(np.asarray(a, dtype=np.float64)))/(-.5625))
         for a in g.axes]
    vol = np.ascontiguousarray(info["vol_mp"], dtype=np.float64)
    kr = np.ascontiguousarray(info["kr_mp"], dtype=np.float64) if i == 3 else None
    if vol.size != 8*(nx-1)*(ny-1)*(nz-1) or (kr is not None and kr.size != vol.size):
        raise ValueError("Unexpected particle data size")
    pen = _penalty(info, rows.size) if mode == 0 else (None,)*4
    nu = g.cfg.poisson
    mass = float(info["mp_num"]) + float(info["me_num"])*((1-2*nu)/(2*(1-nu)))
    indices = np.empty(int(ptr[-1]), dtype=np.int32)
    data = np.empty(len(indices), dtype=np.complex128 if mode == 2 else np.float64)
    arrays = [rows, cols, ptr, indices, data, vol, kr, *h, _tables(i,j), *pen]
    addresses = (ct.c_void_p * len(arrays))(
        *(None if a is None else a.ctypes.data for a in arrays))
    if kernel(*dims, threads, mode, i, j, g.cfg.lam_star, mass, addresses):
        raise ArithmeticError("H8 stencil disagrees with free-row counts")
    return csr_matrix((data, indices, ptr), shape=shape, copy=False)
