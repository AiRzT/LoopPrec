"""Single-case, matrix-free GPU FGMRES refinement study with frozen weights.

Run from the repository root with python -u ncs_validation/scale.py.
All grids sample the same physical inputs. Timings separate common construction,
method setup and iterative solve. A short CUDA warmup precedes each measurement.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from realistic_3d.realistic_mpm_3d import RealisticFlume3DConfig, StretchedMPMGeometry3D, build_stretched_nodes_1d
from realistic_3d.realistic_time_mpm_3d import BatchedRealisticMPM3D
from realistic_3d.realistic_models_3d import RealisticLoopedMPM3D, pack_complex_4, unpack_complex_4_roller
from realistic_3d.train_realistic_3d import COMSOL_DIR, OUT_DIR, load_comsol_benchmark_case

FREE = ('u_free', 'v_free', 'w_free', 'flu_free')
TAU = 0.003


def now():
    torch.cuda.synchronize()
    return perf_counter()


def save(path, row):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def build(scale, case, *, mpm_cls=BatchedRealisticMPM3D):
    # Same tensors as run_ablation_3d.build_single_freq_batch, without importing
    # path-specific plotting scripts or computing any exact reference solution.
    geom = StretchedMPMGeometry3D(RealisticFlume3DConfig(
        nx_node=40*scale, ny_node=12*scale, nz_node=20*scale))
    info = geom.case_masks_and_params(case)
    shape = (1, geom.nz_n, geom.ny_n, geom.nx_n)
    batch = {}
    for k in (*FREE, 'active_node', 'nodal_vol', 'fw_top', 'q_col',
              'vol_mp', 'kr_mp', 'pen_conn', 'pen_N', 'pen_w', 'mp_num', 'me_num',
              'kx', 'ky', 'xc', 'zc'):
        val = np.asarray(info[k] if k in info else case[k])
        dtype = {'b': torch.bool, 'i': torch.long, 'f': torch.float32,
                 'c': torch.complex64}[val.dtype.kind]
        x = torch.as_tensor(val, dtype=dtype, device='cuda')
        batch[k] = x.reshape(shape) if val.shape == (geom.n_nodes,) else x.unsqueeze(0)
    mpm = mpm_cls(geom, torch.device('cuda'))
    x0 = torch.zeros((4, *shape), device='cuda', dtype=torch.complex64)
    x0[3] = batch['q_col']
    lift = torch.zeros_like(x0)
    lift[3] = torch.as_tensor(info['q_dirichlet'].reshape(shape), device='cuda')
    mask = torch.stack([batch[k] for k in FREE])
    rhs = torch.zeros_like(x0)
    rhs[2] = batch['fw_top']

    def apply(x):
        return torch.stack(mpm.apply_operator(*x, batch)) * mask

    # Free-system RHS after lifting prescribed pressure, distinct from r(x0).
    b = rhs * mask - apply(lift)
    bu = b[:3].norm()
    bq = b[3].norm()
    weights = torch.stack((bu, bu, bu, bq)).view(4, 1, 1, 1, 1)
    stats = dict(nodes=geom.n_nodes, dof_full=x0.numel(), dof_free=int(mask.sum()),
                 shape_xyz=list(shape[1:][::-1]), material_points=geom.n_mp,
                 bu_norm=float(bu), bq_norm=float(bq))
    return stats, (mpm, batch, x0, rhs*mask, weights, apply)


def coarse_map(mpm, batch, model, case, neural):
    """Add a correction on the training mesh, using P^T for force restriction.

    P is tensor-product interpolation in physical coordinates. Neither the
    fine nor coarse system matrix is assembled. Coarse data are resampled
    from the material field and the nonlinear model is kept at training size.
    """
    _, (cm, cb, _, _, _, _) = build(1, case)
    pc = cm.precompute_batch(cb)
    gates = model.encode_material(pc['static_feats']) if neural else None
    inv = torch.stack([cb[k] / pc[d] for k, d in zip(FREE, ('du','dv','dw','dp'))])
    free = torch.stack([batch[k] for k in FREE])
    pairs = zip(build_stretched_nodes_1d(mpm.cfg), build_stretched_nodes_1d(cm.cfg))
    matrices = []
    for fine, coarse in pairs:
        P = np.stack([np.interp(fine, coarse, col) for col in np.eye(len(coarse))], 1)
        matrices.append(torch.as_tensor(P, device='cuda', dtype=torch.complex64))

    def transfer(x, down):
        for i in range(3):
            axis = -1-i if down else i-3
            mat = matrices[-axis-1]
            x = (x.transpose(axis, -1) @ (mat if down else mat.T)).transpose(axis, -1)
        return x

    def encode(r):
        dz = transfer(r, True) * inv
        if neural:
            packed = pack_complex_4(*dz)
            rms = packed.square().mean().sqrt().clamp_min(1e-20)
            corr = rms * model.apply_vcycle(packed / rms, gates)
            dz = torch.stack(unpack_complex_4_roller(corr, cb))
        return dz

    def prolong(dz):
        return transfer(dz, False) * free

    def correct(r):
        return prolong(encode(r))

    correct.encode = encode
    correct.prolong = prolong

    return correct


def solve(system, model, method, args, row, path, case, warmup=False):
    mpm, batch, x0, rhs, weights, apply = system
    torch.cuda.reset_peak_memory_stats()
    start = now()
    pre = mpm.precompute_batch(batch)
    gates = model.encode_material(pre['static_feats']) if method == 'learned' else None
    diag = torch.stack([pre[k] for k in ('du', 'dv', 'dw', 'dp')])
    del pre
    factor = weights / diag
    coarse = None
    if method in ('coarse_learned','coarse_jacobi'):
        coarse = coarse_map(mpm, batch, model, case, method=='coarse_learned')
        row.update(coarse_weight=args.coarse_weight)
    start_solve = now()
    row.update(setup_s=start_solve-start, history=[])

    def check(x, iteration):
        r = (rhs - apply(x)) / weights
        eu, eq = float(r[:3].norm()), float(r[3].norm())
        if not (math.isfinite(eu) and math.isfinite(eq)):
            raise FloatingPointError('nonfinite true residual')
        row.update(iters=iteration, eps_u=eu, eps_q=eq, eps_blk=max(eu,eq),
                   converged=max(eu,eq) <= TAU, solve_s=now()-start_solve,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
        row['history'].append([iteration, eu, eq, row['solve_s']])
        if not warmup:
            print(f"{row['scale']}x {method} {iteration}: {eu:.6g} {eq:.6g} {row['solve_s']:.3f}s", flush=True)
            save(path, row)
        return r

    x = x0
    r = check(x, 0)
    limit = 4 if warmup else args.max_it
    m = min(args.restart, limit)
    dtype = getattr(torch, args.basis)
    V = torch.empty((m+1, x.numel()), device='cuda', dtype=dtype)
    Z = torch.empty((m, x.numel()), device='cuda', dtype=x.dtype)
    total = 0
    while total < limit and not row['converged']:
        beta = r.norm()
        V[0] = r.flatten() / beta
        size = min(m, limit-total)
        H = torch.zeros((size+1, size), device='cuda', dtype=dtype)
        for j in range(size):
            total += 1
            dz = V[j].view_as(x).to(x.dtype) * factor
            if coarse is not None:
                dz += args.coarse_weight * coarse(V[j].view_as(x).to(x.dtype) * weights)
            if gates is not None:
                packed = pack_complex_4(*dz)
                rms = packed.square().mean().sqrt().clamp_min(1e-20)
                corr = rms * model.apply_vcycle(packed / rms, gates)
                dz = torch.stack(unpack_complex_4_roller(corr, batch))
            Z[j] = dz.flatten()
            w = (apply(dz) / weights).flatten().to(dtype)
            # Two-pass classical Gram-Schmidt using GEMV instead of N x j temporaries.
            v = V[:j+1]
            for _ in range(2):
                h = (v @ w.conj()).conj()
                H[:j+1,j] += h
                w -= v.T @ h
            hn = w.norm()
            H[j+1,j] = hn
            V[j+1] = w / hn.clamp_min(1e-20)
            k = j+1
            if k % 4 and k != size:
                continue
            hsmall = H[:k+1,:k].cpu().numpy().astype(np.complex128)
            e = np.zeros(k+1, dtype=np.complex128)
            e[0] = float(beta)
            y = np.linalg.lstsq(hsmall, e, rcond=1e-13)[0]
            if k != size and np.linalg.norm(e - hsmall @ y) > 1.42 * TAU:
                continue
            delta = Z[:k].T @ torch.as_tensor(y, device='cuda', dtype=x.dtype)
            candidate = x + delta.view_as(x)
            r = check(candidate, total)
            if row['converged'] or k == size:
                x = candidate
                break
    end = now()
    row.update(status='converged' if row['converged'] else 'iteration_limit',
               total_s=end-start, solve_s=end-start_solve,
               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved())


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', default='Trench3D_ID_Oblique')
    ap.add_argument('--scales', nargs='+', type=int, default=[1,2,3,4,5])
    ap.add_argument('--methods', nargs='+', choices=['learned','jacobi','coarse_learned','coarse_jacobi'], default=['learned','jacobi'])
    ap.add_argument('--coarse-weight', type=float, default=1.)
    ap.add_argument('--basis', choices=['complex64','complex128'], default='complex128')
    ap.add_argument('--max-it', type=int, default=160)
    ap.add_argument('--restart', type=int, default=40)
    ap.add_argument('--out', type=Path, default=Path(__file__).parent/'scaling'/'local')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = COMSOL_DIR / 'cases_manifest.json'
    meta = next(c for c in json.loads(manifest.read_text())['cases'] if c['case_id']==args.case)
    case = load_comsol_benchmark_case(meta)
    weights = OUT_DIR / 'realistic_3d_checkpoints.pt'
    model = RealisticLoopedMPM3D(base=16)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['looped_f'])
    model.cuda().eval().requires_grad_(False)
    config = dict(case=args.case, contrast=meta['k_contrast'], gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, pid=os.getpid(),
                  basis=args.basis, restart=args.restart, max_it=args.max_it, tau=TAU,
                  sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in
                          [manifest, COMSOL_DIR/meta['log10k_grid_file'], weights, Path(__file__)]})
    print(config, flush=True)
    for scale in args.scales:
        gc.collect()
        torch.cuda.empty_cache()
        print('Building', scale, flush=True)
        torch.cuda.reset_peak_memory_stats()
        t = now()
        try:
            stats, system = build(scale, case)
            stats.update(common_build_s=now()-t, build_peak_bytes=torch.cuda.max_memory_allocated())
        except Exception:
            save(args.out / f'x{scale}_build.json', dict(config, scale=scale,
                 status='build_error', error=traceback.format_exc()))
            traceback.print_exc()
            continue
        for method in args.methods:
            path = args.out / f'x{scale}_{method}.json'
            row = dict(config, **stats, method=method, scale=scale, status='warming_up')
            save(path, row)
            try:
                solve(system, model, method, args, dict(row), path, case, warmup=True)
                row['status'] = 'running'
                solve(system, model, method, args, row, path, case)
            except Exception:
                row.update(status='error', error=traceback.format_exc())
                traceback.print_exc()
            save(path, row)
            gc.collect()
            torch.cuda.empty_cache()
        del system


if __name__ == '__main__':
    main()
