"""Verify panel fields, local test scores, mesh inputs, and training metadata without a GPU."""
from replay import *
from scipy.sparse import load_npz
def run():
    summaries=[]
    for key in 'bcde':
        z=sample(key)
        if (here/(key+'_local.npz')).exists():assert hashdata(z)==hashdata(dict(np.load(here/(key+'_local.npz'))))
        for kind in ['weights','centered']:
            p=here/kind/f'{key}.pt'
            meta=json.loads(p.with_suffix('.json').read_text())
            if kind=='weights':
                # The first training was launched before optional centered normalization was added.
                meta.update(adam_lr=.001,centered=False)
            assert hashdata(z)==meta['data_sha256']
            assert sha256(p.read_bytes()).hexdigest()==meta['state_sha256']
            d=torch.load(p,map_location='cpu',weights_only=True)
            a=net_for(key)
            a.load_state_dict(d['state'])
            a.eval()
            c=d['scales']
            def norm(name,v):
                lo,hi=[torch.as_tensor(c[name+t]) for t in ('_min','_max')]
                return (torch.from_numpy(v)-lo)/(hi-lo)
            s=slice(Ntrain+Nval,None)
            t=norm('branch_input' if key=='e' else 'branch_input2',z['t'][s])
            xx=norm('trunk_input',z['xy'])
            with torch.no_grad():
                if key=='e':
                    b=a.branch_net(t)
                    single=a.forward_branch_trunk_fixed(t[:1],xx)
                else:
                    k=norm('branch_input1',z['features'][s])
                    b=a.branchnet_list[0](k)*a.branchnet_list[1](t)
                    single=a.forward_branch_trunk_fixed([k[:1],t[:1]],xx)
                pred=b@a.trunk_net(xx).T
                delta=float((pred[0]-single.ravel()).abs().max())
                assert delta<2.e-5,delta
                u=pred*(c['output_max']-c['output_min'])+c['output_min']
                ref=torch.from_numpy(z['u'][s])
                err=float((((u-ref).norm(dim=1)/ref.norm(dim=1))*100).mean())
                assert abs(err-meta['test_mean_pct'])<.02,(err,meta['test_mean_pct'])
            meta.update(mode=kind,check_cpu_test_mean_pct=err,check_matrix_dot_max=delta)
            summaries.append(meta)
            print(key,kind,meta['epochs'],meta['selected_epoch'],meta['test_mean_pct'],err,delta)
    with (here/'training.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    for kind in ['public','weights','centered']:
        with (here/f'{kind}_replay.csv').open() as f:reports=list(csv.DictReader(f))
        assert len(reports)==5
        for row in reports:
            panel=row['panel']
            z=load(panel)
            A=load_npz(systems/(panel+'_A.npz'))
            if panel=='e':
                A,b=db.picard_step(z['x'],z['boundary'])
                assert np.max(abs(b-z['b']))<1.e-12
            assert np.linalg.norm(A@z['x']-z['b'])/np.linalg.norm(z['b'])<1.e-10
            f=np.load(here/'fields'/f'{kind}_{panel}.npz')
            np.testing.assert_allclose(db.pct(f['pressure'],z['ref']),float(row['node_pct']))
            assert float(row['noem_last_step'])==f['trace'][-1]
            if kind!='public':
                assert row['weight_sha256']==sha256((here/kind/(panel[0]+'.pt')).read_bytes()).hexdigest()
            p=load(panel[0]+'_published')['NOEM']
            np.testing.assert_allclose(db.pct(p,f['published_fem_grid']),float(row['published_NOEM_vs_FEM_pct']))
    print('Verified 8 retrained models, 15 assembled runs, and 5 reference systems.')
if __name__=='__main__':run()
