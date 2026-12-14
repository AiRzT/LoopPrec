"""Run one method/grid per process. Matched H8, restart, lift and acceptance."""
import argparse
import gc
import hashlib
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch
import pyamg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ncs_lbr'))
import strict as st
from adapter import assemble_checked, mg_inputs


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


class Schur:
    style = 'csr'

    def __init__(self, g):
        self.g = g
        self.levels = [g]
        self.ix = torch.nonzero(g.mask.flatten()).ravel()
        blocks, error = assemble_checked(g)
        self.verify_s = assemble_checked.verify_s
        nnz = [int(a.nnz) for a in blocks[:3]]
        if max(nnz) >= 2**31:
            raise OverflowError('CSR indices exceed the int32 implementation')
        print('matrices', nnz, 'probe', error, 'peak RSS', rss(), flush=True)
        np.random.seed(3407)
        self.cycle = st.ex.mg.build(*mg_inputs(g), blocks, 'amg')
        self.stats = dict(levels=self.cycle.levels, nnz=nnz, probe_error=error,
                          fine_csr_GiB=12*sum(nnz)/2**30, verify_s=self.verify_s)

    def step(self, v):
        g = self.g
        r = v*g.W
        val = self.cycle(r.flatten()[self.ix], 3, .4, .6)
        z = torch.zeros_like(r).view(-1).index_copy_(0, self.ix, val).view_as(r)
        return z, g(z).div_(g.W)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('scale', type=int)
    p.add_argument('case', type=int, choices=[-1,-2])
    p.add_argument('method', choices=['lbr','amg','fixed','carry'])
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--cap', type=int, default=6000)
    p.add_argument('--tol', type=float, default=1e-8)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--direct', action='store_true', help='store full Z for learned methods')
    p.add_argument('--restart', type=int, default=16)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.scale > 7 and args.method == 'amg':
        raise ValueError('This experiment budgets host memory for explicit AMG through 7x only')
    label = f'g{args.scale}_case{args.case}_{args.method}'
    torch.set_num_threads(1)
    torch.manual_seed(20261212)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    env = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
               python=platform.python_version(), numpy=np.__version__, pyamg=pyamg.__version__,
               scipy=scipy.__version__, cpu_threads=torch.get_num_threads())
    if args.method != 'amg':
        env['weights_sha256'] = hashlib.sha256(st.ex.CP.read_bytes()).hexdigest()
    st.kernel()
    case, name, contrast = st.ex.bench.sample(args.case)
    now = st.ex.now
    start = now()
    g = st.Grid(case, args.scale, True)
    common = now()-start
    print(label, g.stats, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = now()
    if args.method == 'amg':
        pc = Schur(g)
        info = pc.stats
        mode = 'fixed'
    else:
        net = st.ex.configure()
        pc = st.Hierarchy(net, case, g, True, 'direct' if args.direct else 'packed')
        info = dict(verify_s=0.)
        mode = args.method
    setup = now()-start-info['verify_s']
    setup_peak = torch.cuda.max_memory_allocated()/2**30
    print('setup', setup, 'peak RSS', rss(), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    start = now()
    st.run(pc, 'fixed', 4, 4, args.tol, False)
    warm = now()-start
    for i in range(1, args.reps+1):
        path = args.out / f'{label}_r{i}.json'
        if path.exists():
            raise FileExistsError(path)
        cpu_start = time.process_time()
        x, row = st.run(pc, mode, args.restart, args.cap, args.tol, False)
        cpu = time.process_time()-cpu_start
        row.update(**g.stats, **info, env=env, case=args.case, problem=name, contrast=contrast,
                   solver=args.method, setup_s=setup, common_s=common, setup_peak_GiB=setup_peak,
                   warmup_s=warm, rep=i, process_peak_rss_GiB=rss(), solve_cpu_s=cpu)
        print(label, i, 'solve', row['solve_s'], 'steps', row['steps'], 'GPU GiB',
              row['peak_GiB'], 'GPU residuals', row['u'], row['q'], flush=True)
        field = x[:,0].cpu().numpy()
        audit = st.check(g.cfg, g.axes, g.info, field, threads=3)
        row.update(audit=audit, cpu_pass=max(audit['fp64_u'],audit['fp64_q'])<=args.tol)
        del x, field
        st.save(path, row)
        print('independent', audit['fp64_u'], audit['fp64_q'], flush=True)
        if not row['passed'] or not row['cpu_pass']:
            raise ArithmeticError(f'Failed true residual test: {path}')
    print('complete', label, flush=True)


if __name__ == '__main__':
    main()

