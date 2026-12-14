"""Looped branch recovery for harmonic Biot FGMRES. V and Z are row-stored."""
import numpy as np
import torch
from time import perf_counter


def minimax(gram, norms, tolerance, mu=1e-6):
    """Two physical blocks. Gram[i] is [D_i,h_i]^* [D_i,h_i], D has unit columns."""
    if mu <= 0:
        raise ValueError("A positive ridge ensures a unique weighted solve")
    g = gram / np.maximum(norms, tolerance)[:, None, None]**2
    reg = mu / np.dot(norms, norms)
    eye = np.eye(g.shape[-1]-1)

    def evaluate(t):
        a = t*g[0] + (1-t)*g[1]
        c = np.linalg.solve(a[:-1, :-1]+reg*eye, a[:-1, -1])
        v = np.r_[c, -1.]
        f = (v.conj() @ g @ v).real
        gap = max(f)-t*f[0]-(1-t)*f[1]
        obj = max(f)+reg*np.vdot(c,c).real
        return c, dict(dual=float(t), gap=float(max(gap,0)), obj=float(obj)), f[0]-f[1]

    left, right = 0., 1.
    c, info, diff = evaluate(right)
    if diff < 0:
        c, info, diff = evaluate(left)
        if diff > 0:
            for _ in range(55):
                t = (left+right)/2
                c, info, diff = evaluate(t)
                if info['gap'] < 1e-10:
                    break
                if diff > 0:
                    left = t
                else:
                    right = t
    return c, info


def block_gram(columns):
    # FP64 accumulation. Keep the long input vectors in their native precision.
    rows = []
    for sl in (slice(0,3),slice(3,4)):
        v = [x[sl].flatten() for x in columns]
        rows.extend((a.conj()*b).sum(dtype=torch.complex128)
                    for j,b in enumerate(v) for a in v[:j+1])
    n = len(columns)
    g = np.zeros((2,n,n),np.complex128)
    j,i = np.tril_indices(n)
    g[:,i,j] = torch.stack(rows).cpu().numpy().reshape(2,-1)
    g[:,j,i] = g[:,i,j].conj()
    return g


def project(V, w):
    return (V @ w.flatten().conj()).conj().resolve_conj()


def combine(V, c, like):
    if hasattr(V,'reconstruct'):
        return V.reconstruct(c)
    weights = torch.as_tensor(c, dtype=V.dtype, device=V.device)
    return (V.T @ weights).view_as(like).to(like.device)


def acceptable(old, new, tol):
    return bool(np.isfinite(new).all() and np.all(np.array(new) < np.maximum(old,tol)))


class Recovery:
    def __init__(self, system, fast, diag, spec, mode='lbr', mu=1e-6):
        if not (spec.basis32 and not spec.strong and spec.stride == 1 and spec.omega):
            raise ValueError('Expected single-precision looped steps with post-smoothing')
        if mode not in ('lbr','fine','old','smooth','carry','lbr_carry'):
            raise ValueError(mode)
        self.previous = None
        _, batch, _, self.rhs, self.W, self.apply = system
        self.diag, self.fast, self.spec = diag, fast, spec
        self.ce = batch['me_num']
        self.mode, self.mu = mode, mu
        self.events = []
        self.fast_calls = 0
        self.true_calls = 0

    def branch(self, v):
        """Return PWv and Kv on the free subspace, where K = Ahat PW."""
        r = v*self.W
        u = r/self.diag
        u = u + self.spec.omega*((r-self.fast(u))/self.diag)
        self.fast_calls += 2
        return u, self.fast(u)/self.W

    def adjoint(self, h):
        # Both the residual and each masked operator output vanish outside the
        # free space. The diagonal is 1 on constrained indices.
        m = (self.W.square()/self.diag).to(h.dtype)
        m[3] *= 1j/self.ce
        return (m*self.branch(h.conj()/m)[1]).conj()

    def directions(self, h, V, Z, H):
        """Each tuple contains (physical residual image, coefficient of u, Z weights).
        Use a single small SVD and never form any full split-branch history.
        """
        V0 = V[:-1]
        pinv = np.linalg.pinv(H, rcond=1e-10)
        result = []
        u = None
        if self.mode not in ('old','carry'):
            if self.mode == 'smooth':
                v = h
            else:
                a = project(V0,self.adjoint(h))
                v = combine(V0,a,h)
                del a
            u, ell = self.branch(v)
            p = pinv @ project(V,ell).cpu().numpy()
            e = ell - combine(V,H@p,h)
            if float(e.norm()) > 1e-5*float(ell.norm()):
                result.append((e, 1., -p))
        if self.mode in ('lbr','old','smooth','carry','lbr_carry'):
            hu = h.clone()
            hu[3].zero_()
            q = pinv @ project(V,hu).cpu().numpy()
            k = combine(V,H@q,h)
            if float(k.norm()) > 1e-6*float(h.norm()):
                result.append((k, 0., q))
        if self.previous is not None:
            # The last completed cycle supplied dx and the scaled difference
            # of two true residuals. Remove its image in this cycle's old span.
            _, image = self.previous
            p = pinv @ project(V,image).cpu().numpy()
            r = image-combine(V,H@p,h)
            if float(r.norm()) > 1e-5*float(image.norm()):
                result.append((r, 0., -p, 'carry'))
        return u, result

    def propose(self, x, h, V, Z, H, ev):
        u, cols = self.directions(h,V,Z,H)
        ev['rank'] = len(cols)
        if not cols:
            return None
        g = block_gram([d[0] for d in cols]+[h])
        scales = np.sqrt(g.sum(0).diagonal().real)
        norms = np.sqrt(g[:,-1,-1].real)
        if not np.isfinite(scales).all() or min(scales)<=0:
            return None
        scales[-1] = 1.
        g /= scales[None,:,None]*scales[None,None,:]
        c, metrics = minimax(g,norms,self.spec.tolerance,self.mu)
        ev.update(metrics)
        if not metrics['obj'] < 1.-1e-7 or metrics['gap'] > 1e-6:
            return None
        c /= scales[:-1]
        z = sum(w*d[2] for w,d in zip(c,cols))
        dx = combine(Z,z,h)
        if u is not None:
            dx.add_(u,alpha=complex(sum(w*d[1] for w,d in zip(c,cols))))
        if len(cols[-1])==4:
            dx.add_(self.previous[0],alpha=complex(c[-1]))
        return x+dx

    def __call__(self, step, x, h, V, Z, H):
        start = perf_counter()
        old = [float(h[:3].norm()),float(h[3].norm())]
        ev = dict(step=step, before=old, accepted=False)
        self.events.append(ev)
        y = self.propose(x,h,V,Z,H,ev)
        if y is not None:
            self.true_calls += 1
            r = (self.rhs-self.apply(y))/self.W
            new = [float(r[:3].norm()),float(r[3].norm())]
            ev.update(candidate=new, accepted=acceptable(old,new,self.spec.tolerance))
        ev['seconds'] = perf_counter()-start
        if ev['accepted']:
            return y,r,*new
        return None

