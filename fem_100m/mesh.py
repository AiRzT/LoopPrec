"""Nested body-fitted cross-sections for the frequency-domain trench case.

Extrude positive (x,z) quadrilaterals along y. Every refinement bisects
both reference axes and projects the inner polygon onto the physical circle.
The finite elements themselves have straight edges and bilinear maps.
"""
from pathlib import Path
import json

import numpy as np


def load_case():
    path = (Path(__file__).resolve().parents[1] / "realistic_3d" /
            "comsol_verification" / "cases_manifest.json")
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    return next(c for c in cases if c["case_id"] == "Trench3D_ID_Oblique")


def _indices(m):
    # Rectangle with a square removed. The outermost annulus nodes are
    # shared with this rectangle, including the four valence-five vertices.
    grid = np.full((6*m+1, 16*m+1), -1, np.int32)
    use = np.ones(grid.shape, bool)
    use[3*m+1:5*m, 7*m+1:9*m] = False
    n = int(use.sum())
    grid[use] = np.arange(n, dtype=np.int32)
    ring = np.empty((m+1, 8*m), np.int32)
    ring[:-1] = np.arange(n, n+8*m*m, dtype=np.int32).reshape(m, -1)
    ring[-1] = np.r_[grid[4*m:5*m, 9*m], grid[5*m, 9*m:7*m:-1],
                     grid[5*m:3*m:-1, 7*m], grid[3*m, 7*m:9*m],
                     grid[3*m:4*m, 9*m]]
    return grid, ring


def _cells(grid):
    return np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=-1)


def _subdivide(edges, m):
    points = np.linspace(edges[:-1], edges[1:], m, endpoint=False, axis=1)
    return np.r_[points.ravel(), edges[-1]]


def make(level):
    """Return the 2D mesh and extrusion coordinates, with no 3D connectivity."""
    m = 2**level
    c = load_case()
    centre = np.array([c["xc"], c["zc"]])
    xc, zc = centre
    half, b = .5*c["lx"], .092
    # Symmetric growth ratios on each side, asymmetric physical distances.
    s = np.r_[0., np.cumsum(1.16**np.arange(7))]
    s /= s[-1]
    left = xc-b - (xc-b+half)*s[::-1]
    right = xc+b + (half-xc-b)*s
    left[0], right[-1] = -half, half
    x = _subdivide(np.r_[left, xc, right], m)
    z = _subdivide(np.r_[np.linspace(0., zc-b, 4), zc, zc+b, c["hs"]], m)
    y = np.linspace(-.5*c["ly"], .5*c["ly"], 8*m+1)

    grid, ring = _indices(m)
    j, i = np.nonzero(grid >= 0)
    p = np.empty((i.size+8*m*m, 2), np.float64)
    p[:i.size, 0], p[:i.size, 1] = x[i], z[j]
    phi = np.arange(8*m) * (np.pi/(4*m))
    inner = centre + c["pipe_radius"] * np.column_stack([np.cos(phi), np.sin(phi)])
    t = np.arange(m)[:, None, None] / m
    p[ring[:-1]] = inner + t*(p[ring[-1]] - inner)
    wall_order = ring[0].copy()
    wall = np.zeros(len(p), bool)
    wall[wall_order] = True

    q = _cells(grid)
    q = q[np.all(q >= 0, axis=-1)]
    # Ring uses radius as the first reference direction, angle as the second.
    ar = _cells(np.column_stack([ring, ring[:, 0]]).T).reshape(-1, 4)
    quad = np.ascontiguousarray(np.vstack([q, ar]), dtype=np.int32)
    return dict(p=p, quad=quad, y=y, wall=wall, wall_order=wall_order)


def prolong(coarse, fine):
    """Padded Q1 rows in reference coordinates for neighboring mesh levels."""
    m = len(coarse["wall_order"]) // 8
    if len(fine["wall_order"]) != 16*m:
        raise ValueError("Expected two consecutive levels")
    ids = np.zeros((len(fine["p"]), 4), dtype=np.int32)
    weights = np.zeros(ids.shape, dtype=np.float64)
    for i, (a, b) in enumerate(zip(_indices(m), _indices(2*m))):
        if i == 1:  # Periodic angular coordinate.
            a = np.column_stack([a, a[:, 0]])
            b = np.column_stack([b, b[:, 0]])
        for dz, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            targets = b[dz::2, dx::2]
            valid = targets >= 0
            rows = targets[valid]
            nz, nx = targets.shape
            parents = np.stack([a[j:j+nz, k:k+nx][valid]
                                for j in range(dz+1) for k in range(dx+1)], axis=1)
            n = parents.shape[1]
            ids[rows, :n] = parents
            weights[rows, :n] = 1./n
    return ids, weights
