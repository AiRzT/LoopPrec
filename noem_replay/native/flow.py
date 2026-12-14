"""Generate independent native COMSOL Darcy models from the same boundary data."""
from plate import D,BIN,fmt,rel,np,Path,subprocess,sys,base64,csv,re
S=D.parent/'darcy/systems'
def material(K):
    def segmented(var,expressions):
        text=expressions[-1]
        for i in range(18,-1,-1):
            text=f'if({var}<{(i+11)*.05:.2f}[m],{expressions[i]},{text})'
        return text
    x=[segmented('x',[str(v) for v in row]) for row in K[10:30,10:30]]
    y=segmented('y',x)
    return 'if((x>0.5[m])&&(x<1.5[m])&&(y>0.5[m])&&(y<1.5[m]),'+y+',1)'
def create(key):
    folder=D/('flow_'+key);folder.mkdir(exist_ok=True)
    z=np.load(S/(key+'.npz'))
    bc=z['boundary'][z['bc']].reshape(2,-1)
    ell=key.startswith('d')
    src=(D/'HeatStudy.template').read_text()
    def replace_range(s,start,end,body):
        return s[:s.index(start)]+body+s[s.index(end,s.index(start)):]
    src=replace_range(src,'        String[] holes','        var ph=',('''
        var el=g.create("el","Ellipse");
        el.set("pos",new double[]{1.,1.});el.set("semiaxes",new double[]{.4,.15});el.set("rot",45.);
        g.run();
''' if ell else '        g.run();\n'))
    if ell:
        c='1'
        inner='''
        var inclusion=cp.selection().create("incl","Box");
        inclusion.set("entitydim",2);inclusion.set("condition","inside");
        for(String p1:new String[]{"xmin","ymin"})inclusion.set(p1,.51);
        for(String p1:new String[]{"xmax","ymax"})inclusion.set(p1,1.49);
        if(inclusion.entities(2).length!=1)throw new IllegalStateException("ellipse");
        var high=ph.create("cfeq2","CoefficientFormPDE",2);
        high.selection().set(inclusion.entities(2));high.set("c","1000");high.set("a","0");high.set("f","0");
'''
    elif key=='e':
        c='if((x>0.5[m])&&(x<1.5[m])&&(y>0.5[m])&&(y<1.5[m]),1/(abs(u)+0.1),1)'
        inner='ph.feature("init1").set("u","(edge0(y)*(2[m]-x)+edge1(y)*x)/2[m]");'
    else:c=material(z['K']);inner=''
    if key=='d_flux':
        inner+="""
        for(int side=0;side<2;side++){
            var s=cp.selection().create("flux"+side,"Box");
            s.set("entitydim",1);s.set("condition","inside");
            s.set("ymin",side*w-1e-6);s.set("ymax",side*w+1e-6);
            if(s.entities(1).length!=1)throw new IllegalStateException("flux edge");
            var bd=ph.create("fl"+side,"FluxBoundary",1);bd.selection().set(s.entities(1));bd.set("g","2");
        }
"""
    src=src.replace('set("c","1")','set("c","'+c+'")').replace('        cp.cpl()',inner+'\n        cp.cpl()')
    src=src.replace('        int count=0;', '        int count=0;')
    if not ell:
        src=src.replace('mesh.create("tri","FreeTri");','var map=mesh.create("map","Map");var dist=map.create("dist","Distribution");dist.selection().all();')
        src=src.replace('mesh.getNumElem("tri")','mesh.getNumElem("quad")')
        src=src.replace('long start=System.nanoTime();','dist.set("numelem",(int)Math.round(2/h));long start=System.nanoTime();')
    src=replace_range(src,'        double[][] coords=', '        m.study().create(','''
        double[][] coords=new double[2][G*G+1681];
        for(int j=0;j<G;j++)for(int i=0;i<G;i++){
            coords[0][count]=(2.*i+1)/G;coords[1][count]=(2.*j+1)/G;count++;
        }
        for(int j=0;j<41;j++)for(int i=0;i<41;i++){
            coords[0][count]=i/20.;coords[1][count]=j/20.;count++;
        }
''')
    src=src.replace('create("stat","Stationary");','create("stat","Stationary").set("stol",1.e-8);')
    src=src.replace('integral(ux^2+uy^2)','integral(ux^2+uy^2)')
    for k,v in dict(TAG=key,NCELLS=1,WIDTH=2,GRID=320,OFFSET=0,TRACE=fmt(np.r_[bc[0,::-1],bc[1]]),LEVELS=fmt([.05,.025,.0125,.00625]),MODEL_PATH=(folder/'Flow.mph').as_posix()).items():src=src.replace(k,str(v))
    (folder/'HeatStudy.java').write_text(src,encoding='utf8')
    return folder
def run(key):
    folder=create(key);path=folder/'HeatStudy.java'
    for sub in ('tmp','prefs'):(folder/sub).mkdir(exist_ok=True)
    print('compile',key,flush=True)
    cp=subprocess.run([BIN/'comsolcompile.exe',path],cwd=folder,capture_output=True)
    if cp.returncode or b'ERROR' in cp.stdout+cp.stderr:raise RuntimeError(cp.stdout+cp.stderr)
    print('solve',key,flush=True)
    out=folder/'stdout.log'
    with out.open('wb') as fp:
        p=subprocess.run([BIN/'comsolbatch.exe','-inputfile',folder/'HeatStudy.class','-prefsdir',folder/'prefs','-tmpdir',folder/'tmp','-np','6','-nosave','-batchlog',folder/'progress.log'],cwd=folder,stdout=fp,stderr=subprocess.STDOUT)
    if p.returncode or b'PLATE_DONE' not in out.read_bytes():
        raise RuntimeError(out.read_bytes()[-1200:].decode('utf8',errors='replace'))
    parse(key)
def parse(key):
    folder=D/('flow_'+key)
    log=(folder/'stdout.log').read_bytes().decode('utf8',errors='replace').splitlines()
    ref=np.load(S/(key+'.npz'))
    fine=np.load(S/('d_flux_mesh.npz' if key=='d_flux' else key+'_display_mesh.npz'))['u320']
    dofs=re.findall(r'(?:求解的自由度数[：:]|Number of degrees of freedom solved for:\s*)(\d+)',(folder/'progress.log').read_text(encoding='utf8',errors='replace'))
    rows=[];vals={}
    for line in log:
        if not line.startswith('RESULT '):continue
        _,tag,i,h,tri,ndof,count,E,tm,ts=line.split()
        raw=base64.b64decode(''.join(x.split()[-1] for x in log if x.startswith('FIELD '+i+' ')),validate=True)
        field=np.frombuffer(raw,dtype='>f8').reshape(3,int(count)).astype(float)
        assert np.isfinite(field).all() and (key.startswith('d') or int(tri)==int((2/float(h))**2))
        vals['level'+i]=field
        node=field[0,-1681:];u=field[:,:-1681]
        dif=np.max(abs(node[ref['bc']]-ref['boundary'][ref['bc']]))
        row=dict(case=key,level=i,h=float(h),elements=int(tri),dof=int(dofs[int(i)]),stored_length=int(ndof),boundary_abs=dif,mesh_s=float(tm),study_s=float(ts),vs_Q1_40_nodes_pct=rel(ref['ref'],node),vs_Q1_320_nodes_pct=rel(fine[::8,::8].ravel(),node),delta_field_pct='',delta_grad_pct='')
        if int(i)>0:
            last=vals['level'+str(int(i)-1)][:,:-1681]
            row.update(delta_field_pct=rel(last[0],u[0]),delta_grad_pct=rel(last[1:],u[1:]))
        rows.append(row);print(row,flush=True)
    assert len(rows)==4
    np.savez_compressed(folder/'values.npz',**vals)
    with (folder/'convergence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    for key in sys.argv[1:]:
        if key.startswith('parse-'):parse(key[6:])
        else:run(key)

