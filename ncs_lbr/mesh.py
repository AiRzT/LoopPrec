"""Slab-wise H8 input data for the harmonic Biot solve.

The output has the same ordering as StretchedMPMGeometry3D.case_masks_and_params.
Only the two scalar particle fields survive the slab loop. In particular the
eight-node particle connectivity, shape functions and gradients are never tiled
over the full mesh.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from realistic_3d.realistic_mpm_3d import (
    RealisticFlume3DConfig,
    StretchedMPMGeometry3D,
    build_stretched_nodes_1d,
)


def _axis_map(source, target):
    """Linear cell indices and weights, with constant extrapolation."""
    coord = np.clip(target, source[0], source[-1])
    i = np.clip(np.searchsorted(source, coord, side="right") - 1, 0, len(source)-2)
    t = (coord-source[i]) / (source[i+1]-source[i])
    return ((i, 1.-t), (i+1, t))


def _interpolate(values, axes, points, out):
    """Cartesian specialization of eval_trilinear_log10k, in z,y,x corner order.

    Each target axis has shape (cells, samples). The last three axes of the
    destination index local samples, so x varies fastest within each cell.
    """
    (mx, my, mz) = [_axis_map(src, dst) for src, dst in zip(axes, points)]
    out.fill(0.)
    for iz, wz in mz:
        for iy, wy in my:
            wyz = wz[:, None, None, :, None, None] * wy[None, :, None, None, :, None]
            for ix, wx in mx:
                w = wyz * wx[None, None, :, None, None, :]
                w *= values[iz[:, None, None, :, None, None],
                            iy[None, :, None, None, :, None],
                            ix[None, None, :, None, None, :]]
                out += w


def _soil_fraction(cfg, xc, zc, px, pz, dx, dz):
    """The pipe occupies the same x,z cross-section at every y."""
    r = cfg.pipe_radius
    dx = dx[:, None] / cfg.n_sub
    dz = dz[:, None] / cfg.n_sub
    rr = (px[None, :, None, :]-xc)**2 + (pz[:, None, :, None]-zc)**2
    half_diag = .55 * np.sqrt(dx[None, :, None, :]**2 + dz[:, None, :, None]**2)
    radius = np.sqrt(rr)
    frac = (radius > r).astype(np.float64)
    if cfg.cut_sub > 1:
        iz, ix, sz, sx = np.nonzero(np.abs(radius-r) <= half_diag)
        offs = (np.arange(cfg.cut_sub)+.5)/cfg.cut_sub-.5
        ox, oz = np.meshgrid(offs, offs, indexing="xy")
        cx = px[ix, sx, None] + ox.ravel()[None, :]*dx[ix]
        cz = pz[iz, sz, None] + oz.ravel()[None, :]*dz[iz]
        frac[iz, ix, sz, sx] = np.mean((cx-xc)**2 + (cz-zc)**2 > r*r, axis=1)
    return frac


def _scatter_volumes(vol, full, shape, nodal, reference):
    """Match np.add.at by visiting incident cells and then particles in order."""
    nz, ny, nx, n = vol.shape
    for j in range(7, -1, -1):
        bz, by, bx = j//4, (j//2)%2, j%2
        window = np.s_[bz:bz+nz, by:by+ny, bx:bx+nx]
        for p in range(n):
            nodal[window] += vol[..., p]*shape[p,j]
            reference[window] += full*shape[p,j]


def _boundary(cfg, axes, xc, zc, kx, ky):
    x, y, z = axes
    dx, dy, dz = map(np.diff, axes)
    nx, ny, nz = map(len, axes)
    geom = SimpleNamespace(cfg=cfg, nx_n=nx, ny_n=ny, nz_n=nz,
                           nx_c=nx-1, ny_c=ny-1, nz_c=nz-1,
                           x_nodes_1d=x, y_nodes_1d=y, z_nodes_1d=z,
                           dx_c=dx, dy_c=dy, dz_c=dz,
                           h_pipe_min=float(min(dx.min(), dz.min())))
    penalty = StretchedMPMGeometry3D.build_pipe_surface_penalty(geom, xc, zc)
    gp = .5*(1.+np.array([-1./math.sqrt(3.), 1./math.sqrt(3.)]))
    eta, xi = (v.ravel() for v in np.meshgrid(gp, gp, indexing="ij"))
    shape = np.stack([(1-xi)*(1-eta), xi*(1-eta), (1-xi)*eta, xi*eta], axis=-1)
    fx = x[:-1,None]+xi*dx[:,None]
    fy = y[:-1,None]+eta*dy[:,None]
    phase = np.exp(-1j*(kx*fx[None,:,:]+ky*fy[:,None,:]))
    weight = .25*dx[None,:]*dy[:,None]
    corner = np.arange(ny-1)[:,None]*nx+np.arange(nx-1)[None,:]
    conn = corner[:,:,None]+np.array([0,1,nx,nx+1])
    fw = np.zeros((nz,ny,nx), np.complex128)
    np.add.at(fw[-1].ravel(), np.broadcast_to(conn[:,:,None,:], phase.shape+(4,)),
              -(weight[:,:,None]*phase)[:,:,:,None]*shape)
    qdir = np.zeros_like(fw)
    qdir[-1] = np.exp(-1j*(kx*x[None,:]+ky*y[:,None]))
    return penalty, fw, qdir


def _column(cfg, dz, logk, omega, kw, phase, active):
    """Accumulate the column integral downward, one cell plane at a time."""
    s_eff = cfg.storage + 1./((cfg.lam_star+2.)*cfg.shear_modulus)
    q = np.empty(active.shape, np.complex128)
    q[-1] = phase
    integral = np.zeros_like(phase)
    ky = np.empty((phase.shape[0],phase.shape[1]-1), np.complex128)
    kyx = np.empty_like(phase)
    for iz in range(len(dz)-1, -1, -1):
        kappa = np.sqrt(kw*kw+1j*omega*cfg.gamma_w*s_eff/(10.**logk[iz]))
        ky[1:-1] = .5*(kappa[:-1]+kappa[1:])
        ky[0], ky[-1] = kappa[0], kappa[-1]
        kyx[:,1:-1] = .5*(ky[:,:-1]+ky[:,1:])
        kyx[:,0], kyx[:,-1] = ky[:,0], ky[:,-1]
        integral += kyx*dz[iz]
        q[iz] = phase*np.exp(-integral)
        q[iz, ~active[iz]] = 0.
    return q


def build_mesh(case, scale):
    """Return (configuration, xyz node axes, flat case data) for a 3-D grid."""
    cfg = RealisticFlume3DConfig(nx_node=40*scale, ny_node=12*scale, nz_node=20*scale)
    axes = build_stretched_nodes_1d(cfg)
    x, y, z = axes
    dx, dy, dz = map(np.diff, axes)
    nx, ny, nz = map(len, axes)
    xc, zc = float(case["xc"]), float(case["zc"])
    centers = tuple(.5*(a[1:]+a[:-1]) for a in axes)
    if case.get("log10k_grid") is not None:
        *source, values = case["log10k_grid"]
        logk = np.empty((nz-1,ny-1,nx-1), np.float64)
    else:
        source = centers
        values = logk = np.asarray(case["log10k"], dtype=np.float64)
        if values.shape != (nz-1,ny-1,nx-1):
            raise ValueError("Supply log10k_grid when changing the input mesh")
    values = np.asarray(values, dtype=np.float64)
    sub = (np.arange(cfg.n_sub)+.5)/cfg.n_sub
    px, py, pz = [a[:-1,None] + sub*np.diff(a)[:,None] for a in axes]
    sz, sy, sx = (v.ravel() for v in np.meshgrid(sub, sub, sub, indexing="ij"))
    shape = np.stack([a*b*c for c in (1-sz,sz) for b in (1-sy,sy)
                      for a in (1-sx,sx)], axis=-1)
    n = cfg.n_sub**3
    vol = np.empty((nz-1,ny-1,nx-1,n), np.float64)
    kr = np.empty_like(vol)
    nodal = np.zeros((nz,ny,nx), np.float64)
    reference = np.zeros_like(nodal)
    dxy = dx[None,:]*dy[:,None]
    depth = max(1, 2_000_000//((ny-1)*(nx-1)*n))
    for start in range(0, nz-1, depth):
        end = min(start+depth, nz-1)
        s = slice(start,end)
        slab = slice(start,end+1)
        frac = _soil_fraction(cfg, xc, zc, px, pz[s], dx, dz[s])
        full = dxy[None,:,:]*dz[s,None,None]/n
        particle_shape = (end-start,ny-1,nx-1)+(cfg.n_sub,)*3
        np.multiply(full[:,:,:,None,None,None], frac[:,None,:,:,None,:],
                    out=vol[s].reshape(particle_shape))
        _scatter_volumes(vol[s], full, shape, nodal[slab], reference[slab])
        _interpolate(values, source, (px,py,pz[s]), kr[s].reshape(particle_shape))
        if case.get("log10k_grid") is not None:
            pts = (centers[0][:,None], centers[1][:,None], centers[2][s,None])
            _interpolate(values, source, pts, logk[s,:,:,None,None,None])
    active = nodal > .005*reference
    del reference
    mean = float(np.sum(vol*kr)/np.sum(vol))
    kr -= mean
    np.power(10., kr, out=kr)
    k_ref = 10.**mean
    omega = 2.*math.pi/float(case["period"])
    mp_num = omega*cfg.gamma_w*cfg.storage/k_ref
    me_num = omega*cfg.gamma_w/(k_ref*cfg.shear_modulus)
    w_free = active & (z[:,None,None] > 1e-9)
    u_free = w_free & (np.abs(x)[None,None,:] < .5*cfg.lx-1e-9)
    v_free = w_free & (np.abs(y)[None,:,None] < .5*cfg.ly-1e-9)
    flu_free = active & (z[:,None,None] < cfg.hs-1e-9)
    pen, fw, qdir = _boundary(cfg, axes, xc, zc, float(case["kx"]), float(case["ky"]))
    qcol = _column(cfg, dz, logk, omega, float(case["kw"]), qdir[-1], active)
    info = dict(vol_mp=vol.ravel(), kr_mp=kr.ravel(), mean_log10k=mean,
                mp_num=mp_num, me_num=me_num, nodal_vol=nodal.ravel(),
                active_node=active.ravel(), u_free=u_free.ravel(), v_free=v_free.ravel(),
                w_free=w_free.ravel(), flu_free=flu_free.ravel(), fw_top=fw.ravel(),
                q_dirichlet=qdir.ravel(), q_col=qcol.ravel(),
                pen_conn=pen[0], pen_N=pen[1], pen_w=pen[2])
    return cfg, axes, info


def check_mesh(case, scale=2):
    """Max relative infinity errors against the original mesh on a small grid."""
    cfg, axes, data = build_mesh(case, scale)
    geo = StretchedMPMGeometry3D(cfg)
    expected = geo.case_masks_and_params(case)
    assert data.keys() == expected.keys()
    checks = {}
    for key, item in expected.items():
        a, b = np.asarray(data[key]), np.asarray(item)
        assert a.shape == b.shape and a.dtype == b.dtype, key
        if b.dtype.kind in "biu":
            error = float(np.count_nonzero(a != b))
        else:
            error = float(np.max(np.abs(a-b))/max(1e-300,np.max(np.abs(b))))
        checks[key] = error
        if not error < 1e-12:
            raise AssertionError((key, error))
    return checks
