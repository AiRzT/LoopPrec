"""Assemble the original fixed-stress AMG blocks on an ncs_lbr Grid.

Retain the same active DOFs, particle weights, permeability and cylinder
quadrature as the FP64 residual.  Only the cell samples actually consumed by
assembly.assemble are materialized.  No full particle connectivity is needed.
"""
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import strict as st


class _CellSample:
    """Adapter for the first particle of each cell used by the old assembly."""
    def __init__(self, values, gradient=False):
        self.key = (slice(None, None, 8), 0) if gradient else slice(None, None, 8)
        self.values = torch.from_numpy(values)

    def __getitem__(self, key):
        if key != self.key:
            raise ValueError("The original assembly requested an unavailable H8 sample")
        return self.values


def mg_inputs(g):
    """Minimal CPU axes and CUDA masks for mg.build(m, b, blocks, 'amg')."""
    # mg.build reads only three coordinate lines, preserving interpolation
    # fractions under the original axis-wise affine normalization.
    axes = [torch.from_numpy(x) for x in g.axes]
    m = SimpleNamespace(coord_grid=(axes[0][None, None, :], axes[1][None, :, None],
                                    axes[2][:, None, None]))
    # mg.build accesses coord_grid as a tensor, not a sequence.
    m.coord_grid = torch.stack(torch.broadcast_tensors(*m.coord_grid))
    return m, dict(zip(st.ex.sc.FREE, g.mask.unbind(0)))


def _blocks(g):
    nx, ny, nz = g.xyz
    n = nx * ny * nz
    shape = (nz-1, ny-1, nx-1)
    if g.cfg.n_sub != 2 or g.info is None:
        raise ValueError("Expected a retained 2x2x2 H8 grid")
    # Kuu stores even the structurally present zeros.  Reject an unrepresentable
    # matrix before constructing the legacy int32 CSR on the host or device.
    slots = 9*(3*nx-2)*(3*ny-2)*(3*nz-2)
    constrained = 3*n - sum(int(g.info[k].sum()) for k in st.ex.sc.FREE[:3])
    if slots-162*constrained > np.iinfo(np.int32).max:
        raise OverflowError("Kuu exceeds the int32 CSR range used by mg._upload")

    ix, iy, iz = [np.arange(k-1, dtype=np.int32) for k in (nx, ny, nz)]
    base = (iz[:, None, None]*ny + iy[None, :, None])*nx + ix[None, None, :]
    corners = np.array([0, 1, nx, nx+1, nx*ny, nx*ny+1, nx*ny+nx, nx*ny+nx+1],
                       dtype=np.int32)
    conn = _CellSample(base.reshape(-1, 1) + corners)
    del base
    # Both corners and quadrature points are ordered x-fastest, then y, z.
    nodes = np.arange(8)
    xor = nodes[:, None] ^ nodes[None, :]
    N = np.prod([np.where(xor & bit, .25, .75) for bit in (1, 2, 4)], axis=0)
    grad = []
    for axis, coords in enumerate(g.axes):
        line = (-.5625/np.diff(coords)).reshape(tuple(-1 if j == 2-axis else 1 for j in range(3)))
        grad.append(_CellSample(np.broadcast_to(line, shape).copy().ravel(), gradient=True))
    m = SimpleNamespace(n_nodes=n, nx_n=nx, ny_n=ny, nz_n=nz, n_mp=8*np.prod(shape),
                        cfg=g.cfg, lam=g.cfg.lam_star, N=torch.from_numpy(N),
                        conn=conn, gx=grad[0], gy=grad[1], gz=grad[2])
    keys = (*st.ex.sc.FREE, 'vol_mp', 'kr_mp', 'me_num', 'mp_num',
            'pen_conn', 'pen_N', 'pen_w')
    batch = {k: torch.from_numpy(np.asarray(g.info[k]))[None] for k in keys}
    blocks = st.ex.assemble(m, batch)
    if any(a.nnz > np.iinfo(np.int32).max for a in blocks[:3]):
        raise OverflowError("Explicit AMG matrix cannot be uploaded as int32 CSR")
    return blocks


def _check(g, blocks):
    """Separate real displacement and pressure probes expose cross-block signs.

    Sending a real vector to the real CSR also avoids a complex128 copy of Kuu.
    """
    Kuu, Kqu, S, Kqq, Kuq = blocks
    gen = torch.Generator(device=g.mask.device).manual_seed(20261213)
    errors = []

    def compare(a, b):
        err = float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1.e-300))
        if not np.isfinite(err) or err > 1.e-9:
            raise ArithmeticError(("Mismatch between assembled blocks and FP64 H8", err))
        errors.append(err)

    for is_pressure in (False, True):
        sl = slice(3,4) if is_pressure else slice(0,3)
        v = torch.zeros(g.shape, device=g.mask.device, dtype=torch.complex128)
        v[sl].real.normal_(generator=gen)
        v.mul_(g.mask)
        y = g(v)
        r = v[sl].real[g.mask[sl]].cpu().numpy()
        del v
        a = y[:3][g.mask[:3]].cpu().numpy()
        b = y[3][g.mask[3]].cpu().numpy()
        del y
        if is_pressure:
            compare(Kuq @ r, a)
            compare(Kqq @ r, b)
            # Fixed-stress shift changes only the pressure storage term.
            beta = (1-2*g.cfg.poisson)/(2*(1-g.cfg.poisson))
            scale = 1 + beta*g.info['me_num']/g.info['mp_num']
            q = S @ r
            compare(q.real, b.real)
            compare(q.imag, b.imag*scale)
        else:
            compare(Kuu @ r, a)
            compare(Kqu @ r, b)
    return max(errors)


def assemble_checked(g):
    """Return ((Kuu, Kqu, S_fs, None, None), max_relative_probe_error)."""
    blocks = _blocks(g)
    t = perf_counter()
    error = _check(g, blocks)
    assemble_checked.verify_s = perf_counter()-t
    return (*blocks[:3], None, None), error
