"""CPU complex128 harmonic Biot residuals, independent of the GPU operator.

The caller supplies the actual case passed to scale.build and full complex64
fields. No benchmark manifest, reference solution or CUDA configuration is used.
"""
import numpy as np

from realistic_3d.realistic_mpm_3d import RealisticFlume3DConfig, StretchedMPMGeometry3D


def _product(g, info, x, *, lift=False):
    """Integrate H8 particle stresses, fluid terms and pipe penalty in cell chunks."""
    out = np.zeros_like(x, dtype=np.complex128)
    npt = g.cfg.n_sub**3
    # A pressure-only mudline lift has support only on the uppermost cells.
    start = g.n_mp - g.nx_c * g.ny_c * npt if lift else 0
    chunk = 4096 * npt
    for begin in range(start, g.n_mp, chunk):
        sl = slice(begin, min(begin + chunk, g.n_mp))
        nodes = g.conn[sl][::npt]
        N = g.N[sl].reshape(-1, npt, 8)
        G = np.stack([d[sl].reshape(-1, npt, 8) for d in (g.dN_dx, g.dN_dy, g.dN_dz)])
        volume = info["vol_mp"][sl].reshape(-1, npt)
        kr = info["kr_mp"][sl].reshape(-1, npt)
        local = x[:, nodes]
        grad = np.einsum("dcpa,ica->idcp", G, local)
        div = grad[0, 0] + grad[1, 1] + grad[2, 2]
        q = np.einsum("cpa,ca->cp", N, local[3])
        flux = np.empty_like(grad)
        flux[:3] = grad[:3] + grad[:3].swapaxes(0, 1)
        isotropic = g.cfg.lam_star * div - q
        for d in range(3):
            flux[d, d] += isotropic
        flux[3] = grad[3] * kr
        nodal = np.einsum("idcp,dcpa->ica", flux * volume, G)
        storage = 1j * (info["mp_num"] * q + info["me_num"] * div)
        nodal[3] += np.einsum("cp,cpa->ca", volume * storage, N)
        for d in range(4):
            np.add.at(out[d], nodes, nodal[d])
    if not lift:
        nodes, N, w = (info[key] for key in ("pen_conn", "pen_N", "pen_w"))
        for d in range(3):
            traction = w * (x[d, nodes] * N).sum(axis=1)
            np.add.at(out[d], nodes, traction[:, None] * N)
    return out


def check(case, scale, solutions):
    """Return per-method relative free-block residuals for [4,nz,ny,nx] fields."""
    if not solutions:
        return {}
    cfg = RealisticFlume3DConfig(nx_node=40 * scale, ny_node=12 * scale, nz_node=20 * scale)
    g = StretchedMPMGeometry3D(cfg)
    info = g.case_masks_and_params(case)
    free = np.stack([info[k] for k in ("u_free", "v_free", "w_free", "flu_free")])
    prescribed = np.zeros(free.shape, dtype=np.complex128)
    prescribed[3] = info["q_dirichlet"]
    external = np.zeros_like(prescribed)
    external[2] = info["fw_top"]
    b = (external - _product(g, info, prescribed, lift=True)) * free
    bu, bq = np.linalg.norm(b[:3]), np.linalg.norm(b[3])
    del b
    if not (bu > 0 and bq > 0):
        raise ValueError("Undefined relative residual for a zero or invalid lifted RHS block")

    # Match ncs_validation/fields/check_fp64.py: retain each saved free value
    # and undo only the complex64 rounding of the prescribed mudline pressure.
    rounded = prescribed.astype(np.complex64).astype(np.complex128)
    bc_roundoff = _product(g, info, rounded - prescribed, lift=True) * free
    fixed = ~free
    expected = rounded[fixed]
    del prescribed, rounded
    result = {}
    for name, field in solutions.items():
        field = np.asarray(field)
        if field.shape != (4, g.nz_n, g.ny_n, g.nx_n):
            raise ValueError(f"{name}: unexpected field shape {field.shape}")
        x = field.reshape(free.shape).astype(np.complex128, copy=False)
        if not np.array_equal(x[fixed], expected):
            raise ValueError(f"{name}: prescribed values do not match the complex64 lift")
        r = (external - _product(g, info, x)) * free
        r += bc_roundoff
        result[name] = {"fp64_u": float(np.linalg.norm(r[:3]) / bu),
                        "fp64_q": float(np.linalg.norm(r[3]) / bq)}
        del x, r
    return result
