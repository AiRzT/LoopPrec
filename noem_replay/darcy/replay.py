"""Run source NOEM one_solver with published, retrained, and centered local operators."""
from train import *
from unittest.mock import patch
from scipy.interpolate import griddata,RegularGridInterpolator

class FixedShape(nn.Module):
    """The source energy takes 400 cell values. Supply this geometry to its separate neural branch."""
    def __init__(self,branch,shape):
        super().__init__()
        self.branch=branch
        self.register_buffer('shape',shape)
    def forward(self,x):
        return self.branch(self.shape.expand(x.size(0),-1))

def activate(kind,key):
    don,digest=db.weights(key=='e')
    if kind=='public':
        return don,digest
    p=here/kind/f'{key}.pt'
    z=torch.load(p,map_location='cpu',weights_only=True)
    meta=json.loads(p.with_suffix('.json').read_text())
    digest=sha256(p.read_bytes()).hexdigest()
    assert meta['state_sha256']==digest
    net=net_for(key)
    net.load_state_dict(z['state'])
    net.config.update(z['scales'])
    if key=='d':
        param=np.array([[.4,.15,np.pi/4]])
        assert np.array_equal(geometry(param).ravel(),db.data('ellipse')[0])
        shape=torch.tensor(param,dtype=torch.float32)
        a=torch.tensor(net.config['branch_input1_min'])
        b=torch.tensor(net.config['branch_input1_max'])
        net.branchnet_list[0]=FixedShape(net.branchnet_list[0],(shape-a)/(b-a))
        net.config.update(branch_input1_min=0.,branch_input1_max=1.)
        net.config['branchinfo'][0]['input_size']=400
    don.DON_info.net=net.eval()
    return don,digest

grid=tuple(np.mgrid[0:2:300j,0:2:300j])
def display(xy,p):
    return griddata(xy,p,grid,method='linear')

def one(kind,panel):
    key=panel[0]
    z=load(panel)
    k=z['K'].ravel()[db.central] if key!='e' else None
    bc=z['boundary'][db.bc]
    don,digest=activate(kind,key)
    t0=perf_counter()
    if panel=='d_flux':
        solver=db.lin.one_solver
        def with_flux(**kw):
            kw['q_BC']=z['force'][db.qidx]
            return solver(**kw)
        with patch.object(db.lin,'one_solver',with_flux):field,pxy,vals,stats,trace=db.replay(k,bc,don)
    else:
        field,pxy,vals,stats,trace=db.replay(k,bc,don)
    assert np.isfinite(field).all()
    err=float(np.max(abs(field[db.bc]-bc)))
    field[db.bc]=bc
    g=display(pxy,vals)
    ref=display(db.xy,z['ref'])
    fema=display(z['author'][:,:2],z['author'][:,2])
    noema=load(key+'_published')['NOEM']
    A,b,_=db.assemble(k,field,z['boundary'])
    if panel=='d_flux':b=b+z['force'][db.free]
    residual=np.linalg.norm(A@field[db.free]-b)/np.linalg.norm(b)
    fine=load('d_flux_mesh' if panel=='d_flux' else key+'_display_mesh')['u320'][::8,::8].ravel()
    sigma=db.metrics(field,z['ref'])
    folder=here/'fields'
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f'{kind}_{panel}.npz',pressure=field,noem_grid=g,
        published_fem_grid=fema,reassembled_pressure_grid=ref,trace=trace,pxy=pxy,vals=vals)
    row=dict(panel=panel,mode=kind,**stats,**sigma,boundary_abs=err,reassembled_relative_residual=residual,
        node_vs_320_pct=db.pct(field,fine),grid_vs_same_FEM_pct=db.pct(g,ref),
        grid_vs_published_NOEM_pct=db.pct(g,noema),grid_vs_published_FEM_pct=db.pct(g,fema),
        published_NOEM_vs_FEM_pct=db.pct(noema,fema),published_FEM_vs_same_FEM_pct=db.pct(fema,ref),
        published_NOEM_vs_same_FEM_pct=db.pct(noema,ref),weight_sha256=digest)
    print(panel,kind,row,flush=True)
    return row

if __name__=='__main__':
    for kind in sys.argv[1:] or ['public','weights','centered']:
        rows=[]
        for key in ('b','c','d','d_flux','e'):
            rows.append(one(kind,key))
            with (here/f'{kind}_replay.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[-1]))
                w.writeheader()
                w.writerows(rows)

