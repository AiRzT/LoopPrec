"""Two-GPU z decomposition of the original H8 Biot operator.

Each card owns half the nodes and evaluates one common layer of cells at
the interface. Only input planes cross devices. The two retained output
regions have no overlap, even for the exact-radius surface quadrature.
"""
import numpy as np
import torch

from operator_h8 import Grid, build_mesh, refined_surface


_FREE = ("u_free", "v_free", "w_free", "flu_free")
_DEVICES = (torch.device("cuda:0"), torch.device("cuda:1"))


def _norms(x):
    """Two global FP64 norms, with no halo contributions."""
    local = [torch.stack((u[:3].norm(), u[3].norm())) for u in x]
    return np.hypot(*(v.cpu().numpy() for v in local)).tolist()


class _Tile(Grid):
    """Reuse Grid.launch and Grid.__call__ on a local mesh plus one plane."""
    def __init__(self, grid, rank):
        self.device = _DEVICES[rank]
        nx, ny, nz = grid.xyz
        mid = nz//2
        lo, hi = (0, mid+1) if rank == 0 else (mid-1, nz)
        self.owned = slice(rank, rank+mid)
        self.xyz = (nx, ny, hi-lo)
        self.shape = (4, 1, hi-lo, ny, nx)
        self.count = [0, 0]
        info = grid.info

        def put(a):
            return torch.as_tensor(a, device=self.device)

        x, y, z = grid.axes
        self.data = [put(1./np.diff(a)) for a in (x, y, z[lo:hi])]
        layer = 8*(nx-1)*(ny-1)
        particles = slice(lo*layer, (hi-1)*layer)
        self.data.extend(put(info[k][particles]) for k in ("vol_mp", "kr_mp"))
        self.args = (*self.xyz, *(v.data_ptr() for v in self.data),
                     grid.cfg.lam_star, info["mp_num"], info["me_num"])
        plane = nx*ny
        nodes = slice(lo*plane, hi*plane)
        self.mask = put(np.stack([info[k][nodes] for k in _FREE])).view(self.shape)

        # Corner zero is the lower z face. A quadrature point on the shared
        # cell layer must be evaluated by both cards for opposite test nodes.
        conn = info["pen_conn"]
        cell_z = conn[:, 0] // plane
        take = (cell_z >= lo) & (cell_z < hi-1)
        self.conn = put(conn[take] - lo*plane)
        self.N = put(info["pen_N"][take])
        self.w = put(info["pen_w"][take])
        self.N32, self.w32 = self.N.float(), self.w.float()

    def diagonal(self, mask):
        d = torch.zeros((5, int(np.prod(self.xyz))), device=self.device, dtype=torch.float32)
        self.launch(2, d, d)
        penalty = torch.zeros_like(d[0])
        penalty.scatter_add_(0, self.conn.flatten(),
                             (self.N32.square()*self.w32[:, None]).flatten())
        d[:3] += penalty
        d[3].hypot_(d[4])
        own = d[:4].view(self.shape)[:, :, self.owned].contiguous()
        return own.clamp_min_(1.e-12).masked_fill_(~mask, 1.)


class Slabs:
    """Grid interface for two lists of owned tensors on CUDA devices 0 and 1.

    shape describes one owned slab. xyz, axes, global_shape, info and stats
    describe the original domain. All calls use the devices' default streams.
    """
    def __init__(self, case, s, refine=True):
        if torch.cuda.device_count() < 2:
            raise RuntimeError("Slabs needs two visible CUDA devices")
        self.s = s
        self.cfg, self.axes, self.info = build_mesh(case, s)
        if refine:
            refined_surface(case, self.cfg, self.axes, self.info, s)
        self.xyz = tuple(map(len, self.axes))
        nx, ny, nz = self.xyz
        if nz % 2:
            raise ValueError("Symmetric slabs require an even number of z nodes")
        self.global_shape = (4, 1, nz, ny, nx)
        self.shape = (4, 1, nz//2, ny, nx)
        self.devices = _DEVICES
        self.tiles, self.mask, self.diag, self.ce = [], [], [], []
        self.count = [0, 0]
        lift = []
        for rank, dev in enumerate(self.devices):
            with torch.cuda.device(dev), torch.cuda.stream(torch.cuda.default_stream(dev)):
                tile = _Tile(self, rank)
                self.tiles.append(tile)
                mask = tile.mask[:, :, tile.owned].contiguous()
                self.mask.append(mask)
                self.diag.append(tile.diagonal(mask))
                self.ce.append(torch.tensor([self.info["me_num"]], device=dev, dtype=torch.float32))
                lift.append(torch.zeros(self.shape, device=dev, dtype=torch.complex128))
                if rank == 1:
                    top = slice(-ny*nx, None)
                    self.fw = torch.as_tensor(self.info["fw_top"][top].reshape(ny, nx), device=dev)
                    lift[1][3, 0, -1].copy_(torch.from_numpy(
                        self.info["q_dirichlet"][top].reshape(ny, nx)))
        bu, bq = _norms(self.raw_residual(lift))
        self.W64 = [torch.tensor([bu, bu, bu, bq], dtype=torch.float64, device=dev)
                    .view(4, 1, 1, 1, 1) for dev in self.devices]
        self.W = [v.float() for v in self.W64]
        self.stats = dict(scale=s, shape=self.xyz,
                          dof=sum(int(self.info[k].sum()) for k in _FREE),
                          particles=self.info["vol_mp"].size,
                          penalty=len(self.info["pen_w"]), bu=bu, bq=bq)

    def __call__(self, x):
        dtype = x[0].dtype
        if len(x) != 2 or dtype not in (torch.complex64, torch.complex128) or any(
                a.device != dev or a.dtype != dtype or a.shape != self.shape
                for a, dev in zip(x, self.devices)):
            raise ValueError("Expected matching complex fields on the two owned slabs")
        # Pack both face planes before launching either local H8 operation.
        # Contiguous copies allow PyTorch to handle PCIe links without P2P.
        low = x[0][:, :, -1:].resolve_conj().contiguous()
        high = x[1][:, :, :1].resolve_conj().contiguous()
        halos = (high.to(self.devices[0], non_blocking=True),
                 low.to(self.devices[1], non_blocking=True))
        out = []
        for rank, tile in enumerate(self.tiles):
            with torch.cuda.device(tile.device), torch.cuda.stream(torch.cuda.default_stream(tile.device)):
                inputs = (x[0], halos[0]) if rank == 0 else (halos[1], x[1])
                padded = torch.cat(inputs, dim=2)
                y = tile(padded)
                out.append(y[:, :, tile.owned].contiguous())
                del padded, y
        self.count[int(dtype == torch.complex128)] += 1
        return out

    def initial(self):
        q = self.info["q_col"].reshape(self.global_shape[-3:])
        parts = []
        for dev, block in zip(self.devices, np.split(q, 2)):
            x = torch.zeros(self.shape, device=dev, dtype=torch.complex128)
            x[3, 0].copy_(torch.from_numpy(block))
            parts.append(x)
        return parts

    def raw_residual(self, x):
        if x[0].dtype != torch.complex128:
            raise TypeError("True residual requires complex128 states")
        r = [v.neg_() for v in self(x)]
        r[1][2, 0, -1] += self.fw*self.mask[1][2, 0, -1]
        return r

    def residual(self, x):
        r = self.raw_residual(x)
        for v, w in zip(r, self.W64):
            v.div_(w)
        norms = _norms(r)
        if not np.isfinite(norms).all():
            raise FloatingPointError(norms)
        return [a.to(torch.complex64) for a in r], norms
