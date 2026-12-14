"""Numeric CSR updates of the Biot displacement block on a fixed particle grid."""
import numpy as np
from scipy import sparse as sp


class ElasticUpdate:
    """Compress each distinct particle stiffness block once, and reuse its topology.

    Inputs follow the assembly names in run_time_benchmark_case. The six local
    matrices are ordered uu, uv, uw, vv, vw, ww. They already include particle
    volume. Only the active particle stiffness ratios (G/G0) change per solve.
    """
    def __init__(self, n, free, rb, cb, local6, pen_rows=(), pen_cols=(), pen_values=()):
        p, d, _ = local6[0].shape
        self.nactive = p
        key = rb * np.int64(n) + cb
        pkey = np.asarray(pen_rows, dtype=np.int64) * n + np.asarray(pen_cols, dtype=np.int64)
        perm = np.argsort(key, kind="stable")
        sorted_keys = key[perm]
        scalar_keys = np.union1d(sorted_keys, pkey)
        size = scalar_keys.size
        ptr = np.searchsorted(sorted_keys, scalar_keys).astype(np.int32)
        ptr = np.append(ptr, np.int32(perm.size))
        particle = (perm // (d*d)).astype(np.int32)
        self.weights = [sp.csr_matrix((mat.ravel()[perm], particle, ptr), shape=(size, p))
                        for mat in local6]
        self.penalty = np.zeros(size)
        if pkey.size:
            np.add.at(self.penalty, np.searchsorted(scalar_keys, pkey), pen_values)
        rr, cc = np.divmod(scalar_keys, n)
        node_ptr = np.searchsorted(rr, np.arange(n+1)).astype(np.int32)
        cc = cc.astype(np.int32)
        def ids(k):
            values = np.arange(1+k*size, 1+(k+1)*size, dtype=np.int32)
            return sp.csr_matrix((values, cc, node_ptr), shape=(n,n))
        uu, uv, uw, vv, vw, ww = map(ids, range(6))
        lut = sp.bmat([[uu,uv,uw], [uv.T,vv,vw], [uw.T,vw.T,ww]], format="csr")[free][:,free]
        lut.sort_indices()
        self.slots = lut.data - 1
        self.ptr, self.cols, self.shape = lut.indptr, lut.indices, lut.shape

    def __call__(self, g_active):
        values = [op @ g_active for op in self.weights]
        for i in (0,3,5):
            values[i] += self.penalty
        return sp.csr_matrix((np.concatenate(values)[self.slots], self.cols, self.ptr),
                             shape=self.shape, copy=False)

    @property
    def cache_bytes(self):
        arrays = [self.slots, self.ptr, self.cols, self.penalty]
        arrays.extend(a for op in self.weights for a in (op.data, op.indices, op.indptr))
        return sum({a.ctypes.data:a.nbytes for a in arrays}.values())
