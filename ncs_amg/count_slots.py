"""Count structural CSR entries from H8 masks, without allocating sparse blocks."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import convolve1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ncs_lbr'))
import strict as st
from mesh import build_mesh


def count(info, shape):
    u,v,w,q = [info[k].reshape(shape) for k in st.ex.sc.FREE]
    d = u.astype(np.int16) + v + w

    def neighbors(x):
        r = x.astype(np.int16)
        for axis in range(3):
            r = convolve1d(r, [1,1,1], axis, mode='constant', cval=0)
        return r

    nd = neighbors(d)
    slots = [int((d*nd).sum(dtype=np.int64)), int(nd[q].sum(dtype=np.int64)),
             int(neighbors(q)[q].sum(dtype=np.int64))]
    nu, nq = int(d.sum()), int(q.sum())
    return dict(dof=nu+nq, n_u=nu, n_q=nq, slots=slots, int32_ok=max(slots)<2**31,
                value_column_GiB=sum(slots)*12/2**30,
                nominal_row_ptr_GiB=4*(nu+2*nq+3)/2**30)


if __name__=='__main__':
    out = Path(sys.argv[1])
    case = st.ex.bench.sample(-1)[0]
    rows = []
    for s in [4,5,7,14]:
        cfg, axes, info = build_mesh(case, s)
        row = count(info, tuple(map(len, axes[::-1])))
        del info
        row.update(scale=s,case=-1)
        print(row, flush=True)
        rows.append(row)
    assert rows[-1]['dof']==103050746 and not rows[-1]['int32_ok']
    with (out/'structural_slots.json').open('x') as f:
        json.dump(rows, f, indent=2)

