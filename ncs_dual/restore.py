"""Two-GPU Looped branch recovery for a completed packed FGMRES cycle.

Each row of the Arnoldi history is split along z. Only reduced coefficients
and Gram entries are brought to the CPU. The caller checks the FP64 residual
of any candidate before committing it.
"""
import numpy as np
import torch

from recovery import minimax, project


def _sum_small(parts):
    """Launch both local reductions before synchronizing to read the results."""
    return sum(t.cpu().numpy().astype(np.complex128, copy=False) for t in parts)


def _project(V, field):
    return _sum_small([project(v, w) for v, w in zip(V, field)])


def _combine(V, c, shapes):
    return [(v.T @ torch.as_tensor(c, dtype=v.dtype, device=v.device)).view_as(w)
            for v, w in zip(V, shapes)]


def _branch(g, v):
    """Apply P W and K = W^-1 A P W with global halo exchanges in g."""
    r = [a*w for a, w in zip(v, g.W)]
    u = [b/d for b, d in zip(r, g.diag)]
    az = g(u)
    for z, b, y, d in zip(u, r, az, g.diag):
        z.add_(b.sub_(y).div_(d), alpha=.18)
    del r, az, b, y
    return u, [y/w for y, w in zip(g(u), g.W)]


def _selected(g, h, V):
    """Compute V* K* h, then recover the fine column in both slabs."""
    M = [(w.square()/d).to(t.dtype) for w, d, t in zip(g.W, g.diag, h)]
    for m, ce in zip(M, g.ce):
        m[3].mul_(1j/ce)
    del m
    # K* h = conj(M K(conj(h)/M)). h is zero on constrained entries.
    tmp, image = _branch(g, [t.conj()/m for t, m in zip(h, M)])
    del tmp
    a = _project(V, [y.mul_(m).conj() for m, y in zip(M, image)])
    del M, image
    return _branch(g, _combine(V, a, h))


def _gram(columns):
    """Blockwise [e,k,h]^* [e,k,h] with FP64 sums over both slabs."""
    parts = []
    for slab in zip(*columns):
        rows = []
        for sl in (slice(0, 3), slice(3, 4)):
            vec = [x[sl].flatten() for x in slab]
            rows.extend((a.conj()*b).sum(dtype=torch.complex128)
                        for j, b in enumerate(vec) for a in vec[:j+1])
        parts.append(torch.stack(rows))
    n = len(columns)
    gram = np.zeros((2, n, n), dtype=np.complex128)
    j, i = np.tril_indices(n)
    gram[:, i, j] = _sum_small(parts).reshape(2, -1)
    gram[:, j, i] = gram[:, i, j].conj()
    return gram


@torch.inference_mode()
def propose(pc, x, h, V, H, C, tol, ev):
    """Return [candidate_gpu0, candidate_gpu1] or None. Leave x,h,V,C unchanged."""
    g = pc.g
    if len(V) != 2 or V[0].device == V[1].device:
        raise ValueError("Expected Arnoldi slabs on two different devices")
    pinv = np.linalg.pinv(H, rcond=1e-10)
    u, ell = _selected(g, h, [v[:-1] for v in V])
    ell_norms = [a.norm() for a in ell]
    p = pinv @ _project(V, ell)
    e = [a.sub_(b) for a, b in zip(ell, _combine(V, H@p, h))]
    del ell
    hu = [a.clone() for a in h]
    for a in hu:
        a[3].zero_()
    q = pinv @ _project(V, hu)
    del hu, a
    k = _combine(V, H@q, h)
    gram = _gram([e, k, h])
    del e, k
    scales = np.sqrt(gram.sum(0).diagonal().real)
    keep = [0] if scales[0] > 1e-5*np.hypot(*map(float, ell_norms)) else []
    if scales[1] > 1e-6*scales[2]:
        keep.append(1)
    ev['rank'] = len(keep)
    if not keep or not np.isfinite(scales).all() or scales[2] <= 0:
        return None
    norms = np.sqrt(gram[:, -1, -1].real)
    ids = keep + [2]
    gram = gram[:, ids, :][:, :, ids]
    scales = scales[ids]
    scales[-1] = 1.
    gram /= scales[None, :, None]*scales[None, None, :]
    c, metrics = minimax(gram, norms, tol, mu=1e-6)
    ev.update(metrics)
    if not metrics['obj'] < 1.-1e-7 or metrics['gap'] > 1e-6:
        return None
    weights = np.zeros(2, dtype=np.complex128)
    weights[keep] = c/scales[:-1]
    s, t = weights
    dx = pc.reconstruct(V, C, t*q-s*p)
    return [base + dz.add_(a, alpha=complex(s)) for base, dz, a in zip(x, dx, u)]
