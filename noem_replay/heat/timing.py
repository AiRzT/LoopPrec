"""Single-sample CPU replication of the timed region of time_study.run()."""
from sweep import *
from heat_transfer.fem_solver.element import don_element
modpath=H/'multi_hole_problem/time_study.py'
def read_solver():
    # Stop before plotting. No changes to the timed sections of run().
    src=modpath.read_text(encoding='utf-8')
    cut=src.index('    import heat_transfer.multi_hole_problem.visualization')
    src=src[:cut]+"""    return fem_time,don_time,ele_cal_time, fem_node, don_node, fem_T, don_T, don_hole_outline_indices_list
"""
    code={}
    exec(compile(src,str(modpath),'exec'),code)
    return code['run']
def guard(net_name,**kw):
    # Upstream DON_info.initialize writes back to the loaded checkpoint.
    # Load the same data and leave the weights on disk untouched.
    assert Path(net_name)==H/'deeponet.pth'
    assert (kw['x_len'],kw['y_len'],kw['r'],kw['is_zeromean'])==(.8,.8,.15,True)
    getnet()
if __name__=='__main__':
    solve=read_solver()
    don_element.DON_info.initialize=staticmethod(guard)
    print('source',hashlib.sha256(modpath.read_bytes()).hexdigest(),flush=True)
    for arg in sys.argv[1:]:
        n=int(arg); bc=cases(n)[0][0]; l=len(bc)//2
        print('start n',n,flush=True)
        tf,tn,te,xy,z,v,u,h=solve(bc[:l],bc[l:],1.5*n,1.5*n,n,n,H/'deeponet.pth','unused',here)
        gap=None
        field=systems/f'heat_{n*n}_fields.npz'
        if field.exists():
            with np.load(field) as d:
                np.testing.assert_allclose(z,d['outer_nodes'])
                gap=100*rel(u,d['outer_T'])
        out=dict(n=n,holes=n*n,sample=0,nf=len(xy),nn=len(z),tf=tf,tn=tn,neural_s=te,ratio=tf/tn,outer_gap_pct=gap)
        np.savez_compressed(systems/f'timing_{n}.npz',xy=xy,z=z,v=v,u=u,h=h)
        print(out,flush=True)
        (tables/f'time_{n}.json').write_text(json.dumps(out,indent=2))

