import com.comsol.model.*;
import com.comsol.model.physics.*;
import com.comsol.model.util.ModelUtil;
import java.io.*;
import java.nio.file.*;
import java.util.*;

/** Native 3D Biot finite element benchmark. Run through run_suite.py. */
public class LiteratureBiot {
    private static final String COMP="comp1", GEOM="geom1";
    private final Path ROOT, WORK;
    private final String tag,tier;
    private final boolean transientCase,hasPipe;
    private final Properties config=new Properties();
    private final Model m;
    private int[] pipe,bottom,top,sides;
    private LiteratureBiot() throws IOException {
        
        try(Reader in=Files.newBufferedReader(Paths.get("job.properties"))) {config.load(in);}
        ROOT=Paths.get(config.getProperty("root")); tag=config.getProperty("case_id");
        tier=config.getProperty("tier"); WORK=ROOT.resolve("work").resolve(tag+"_"+tier); hasPipe=Boolean.parseBoolean(config.getProperty("has_pipe"));
        transientCase=config.getProperty("regime").equals("time");
        m=ModelUtil.create("Biot"); m.modelPath(WORK.toString()); m.label(tag+" ("+tier+")");
        m.component().create(COMP,true);
    }

    private void param(String name, String input, String unit) {
        m.param().set(name, config.getProperty(input) + unit);
    }

    private void parameters() {
        param("Lx","lx","[m]"); param("Ly","ly","[m]"); param("Hs","hs","[m]");
        param("xc","xc","[m]"); param("zc","zc","[m]"); param("R","pipe_radius","[m]");
        param("T0","period_s","[s]"); param("kx","kx","[1/m]"); param("ky","ky","[1/m]");
        param("P0","p0_pa","[Pa]"); param("G0","G0_pa","[Pa]"); param("nu0","nu","");
        param("storage","storage_pa_inv","[1/Pa]");
        m.param().set("rho_w","1000[kg/m^3]"); m.param().set("alphaB","1");
        param("gamma_w","gamma_w","[N/m^3]");
        m.param().set("freq0","1/T0"); m.param().set("om","2*pi*freq0");
        if (transientCase) {
            param("gamma_sub","gamma_sub","[N/m^3]"); param("sig_floor","sigma_floor","[Pa]");
            param("ru_max","ru_max",""); param("a_soft","alpha_soft","");
            param("csr_rate","c_rate",""); param("csr_half","c_half","");
            for(String key:new String[]{"ramp_waves","sigma_factor","beta_fb","csr_th","q_gain"}) param(key,key,"");
            param("m_v","m_v","[1/Pa]"); param("Ksoil","k_soil","[m/s]");
            param("n_per","steps_per_wave","");
            m.param().set("dt_step","T0/n_per");
        }
    }

    private int[] box(String name, String... limits) {
        return boxDim(2,name,limits);
    }

    private int[] boxDim(int dim, String name, String... limits) {
        m.component(COMP).selection().create(name, "Box");
        var s = m.component(COMP).selection(name);
        s.set("entitydim",dim); s.set("condition","inside");
        String[] props = {"xmin","xmax","ymin","ymax","zmin","zmax"};
        for (int i=0; i<6; ++i) s.set(props[i],limits[i]);
        return s.entities(dim);
    }

    private void geometry() {
        var g = m.component(COMP).geom().create(GEOM,3);
        var b = g.create("blk","Block");
        b.set("size",new String[]{"Lx","Ly","Hs"}); b.set("pos",new String[]{"-Lx/2","-Ly/2","0"});
        if(hasPipe) {
        var c = g.create("cyl","Cylinder");
        c.set("r","R"); c.set("h","Ly"); c.set("axis",new int[]{0,1,0});
        c.set("pos",new String[]{"xc","-Ly/2","zc"});
        var d = g.create("soil","Difference");
        d.selection("input").set("blk"); d.selection("input2").set("cyl");
        }
        g.run();
        m.param().set("tol_b","1e-6[m]");
        bottom=box("bottom","-inf","inf","-inf","inf","-tol_b","tol_b");
        top=box("mud","-inf","inf","-inf","inf","Hs-tol_b","Hs+tol_b");
        pipe=hasPipe ? box("pipeb","xc-R-tol_b","xc+R+tol_b","-inf","inf","zc-R-tol_b","zc+R+tol_b") : new int[0];
        int[] xm=box("xm","-Lx/2-tol_b","-Lx/2+tol_b","-inf","inf","-inf","inf");
        int[] xp=box("xp","Lx/2-tol_b","Lx/2+tol_b","-inf","inf","-inf","inf");
        int[] ym=box("ym","-inf","inf","-Ly/2-tol_b","-Ly/2+tol_b","-inf","inf");
        int[] yp=box("yp","-inf","inf","Ly/2-tol_b","Ly/2+tol_b","-inf","inf");
        if(bottom.length!=1 || top.length!=1 || xm.length!=1 || xp.length!=1 ||
           ym.length!=1 || yp.length!=1 || (hasPipe && pipe.length==0)) throw new IllegalStateException("Empty/ambiguous face selection");
        sides=new int[]{xm[0],xp[0],ym[0],yp[0]};
        Set<Integer> faces=new HashSet<>();
        for(int[] group:new int[][]{bottom,top,pipe,sides})
            for(int face:group) if(!faces.add(face)) throw new IllegalStateException("Overlapping faces");
        if(faces.size()!=g.getNBoundaries()) throw new IllegalStateException("Unclassified boundary");
        System.out.printf("BOUNDARIES %s %s bottom=%s mud=%s pipe=%s rollers=%s%n",tag,tier,
                Arrays.toString(bottom),Arrays.toString(top),Arrays.toString(pipe),Arrays.toString(sides));
    }

    private void constitutive() {
        if(!transientCase) {
        var k=m.func().create("klog","Interpolation");
        k.set("source","file"); k.set("struct","grid");
        k.set("filename",ROOT.resolve(config.getProperty("log10k_grid_file")).toString());
        k.set("funcs",new String[][]{{"klog","1"}});
        k.set("interp","linear"); k.set("extrap","const"); k.set("argunit",new String[]{"m","m","m"});
        k.set("fununit","1"); k.importData();
        }
        var v=m.component(COMP).variable().create("var1");
        v.set("Kfield",transientCase?"Ksoil":"10^klog(x,y,z)*1[m/s]");
        if (transientCase) {
            v.set("p_mud","P0*0.5*(1-cos(pi*min(1,t/(ramp_waves*T0))))*sin(om*t-kx*x-ky*y)");
            v.set("sig_v0","max(gamma_sub*sigma_factor*(Hs-z),sig_floor)");
            v.set("G_eff","G0*(1-a_soft*min(max(ru,0),ru_max))");
            v.set("tau_eq","solid.mises/sqrt(3)");
            v.set("sig_eff","max(sig_v0-beta_fb*max(p,0[Pa]),0.18*sig_v0)");
            v.set("CSR_exc","max(tau_eq/sig_eff-csr_th,0)");
            v.set("CSR2","CSR_exc^2");
            v.set("ru_rhs","(csr_rate/T0)*(CSR2/(csr_half+CSR2))*max(ru_max-ru,0)");
            v.set("Qliq","rho_w*q_gain*(m_v/(G_eff/G0))*sig_v0*ru_rhs");
        } else {
            v.set("p_mud","P0*exp(-i*(kx*x+ky*y))"); v.set("G_eff","G0");
        }
    }

    private void physics() {
        var cp=m.component(COMP);
        Physics s=cp.physics().create("solid","SolidMechanics",GEOM);
        s.prop("StructuralTransientBehavior").set("StructuralTransientBehavior","Quasistatic");
        s.prop("ShapeProperty").set("order_displacement","1");
        var le=s.feature("lemm1");
        le.set("E_mat","userdef"); le.set("E","2*G_eff*(1+nu0)");
        le.set("nu_mat","userdef"); le.set("nu","nu0"); le.set("rho_mat","userdef"); le.set("rho","2000[kg/m^3]");
        s.create("fixbot","Fixed",2).selection().set(bottom); if(hasPipe) s.create("fixpipe","Fixed",2).selection().set(pipe);
        s.create("rol1","Roller",2).selection().set(sides);
        var load=s.create("wave","BoundaryLoad",2); load.selection().set(top);
        load.set("FperArea",new String[]{"0","0","-p_mud"});
        Physics dl=cp.physics().create("dl","PorousMediaFlowDarcy",GEOM);
        // In the excess-pressure formulation gravity loading is disabled.
        // COMSOL then uses g_const in its K-to-permeability conversion unless
        // the actual equation-view coefficient is set explicitly.
        dl.featureInfo("info").set("dl.g",new String[]{"gamma_w/rho_w"});
        dl.prop("PhysicalModelProperty").set("pref","0[Pa]");
        dl.prop("EquationForm").set("form",transientCase?"Transient":"Frequency");
        if(!transientCase) { dl.prop("EquationForm").set("freq_src","userdef"); dl.prop("EquationForm").set("freq","freq0"); }
        dl.prop("ShapeProperty").set("order_pressure","2");
        var pm=dl.feature("porous1");
        pm.set("storageModelType","userdef"); pm.set("Sp","storage"); pm.set("permeabilityModelType","conductivity");
        var matrix=pm.feature("pm1"); matrix.set("permeabilityModelType","conductivity");
        matrix.set("K","Kfield"); matrix.set("epsilon_mat","userdef"); matrix.set("epsilon","0.4");
        var water=pm.feature("fluid1"); water.set("rho_mat","userdef"); water.set("rho","rho_w");
        water.set("mu_mat","userdef"); water.set("mu","1e-3[Pa*s]");
        var pr=dl.create("wavep","Pressure",2); pr.selection().set(top); pr.set("p0","p_mud");
        var src=dl.create("source","MassSource",3); src.selection().all();
        src.set("Qm",transientCase?"Qliq":"-rho_w*i*om*alphaB*solid.evol");
        var coupling=cp.multiphysics().create("poro","PoroelasticCoupling",3);
        coupling.selection().all(); coupling.set("alphaB_mat","userdef"); coupling.set("alphaB","alphaB");
        coupling.set("pfref_src","root.comp1.dl.pref");
        if(transientCase) {
            // The active transient coupling supplies its own storage to Darcy
            // and supersedes porous1.Sp. Specify the benchmark Biot storage
            // here so both the assembled storage term and dl.Sp use it.
            coupling.featureInfo("info").set("poro.Sp",new String[]{"storage"});
        }
        if(hasPipe) {
        var pipeMax=cp.cpl().create("maxpipe","Maximum");
        pipeMax.selection().geom(GEOM,2); pipeMax.selection().set(pipe);
        }
        cp.cpl().create("intsoil","Integration").selection().all();
        if(transientCase) {
            Physics ode=cp.physics().create("dode","DomainODE",GEOM);
            ode.field("dimensionless").field("ru"); ode.field("dimensionless").component(new String[]{"ru"});
            ode.prop("ShapeProperty").set("order","0");
            ode.feature("dode1").set("f","ru_rhs"); ode.feature("dode1").set("da","1"); ode.feature("dode1").set("ea","0");
            ode.feature("init1").set("ru","0");
            var min=cp.cpl().create("minsoil","Minimum"); min.selection().all();
        }
    }

    private static void size(MeshFeature f, double h) {
        f.set("custom","on"); f.set("hmaxactive",true); f.set("hmax",h);
    }

    private int mesh() {
        double bulk=Double.parseDouble(config.getProperty("bulk")), wall=Double.parseDouble(config.getProperty("wall")), topSize=Double.parseDouble(config.getProperty("top"));
        var mesh=m.component(COMP).mesh().create("mesh1");
        mesh.feature("size").set("custom","on"); mesh.feature("size").set("hmax",bulk);
        mesh.feature("size").set("hmin",(hasPipe?wall:topSize)/3); mesh.feature("size").set("hgrad",1.35);
        // Set curvature explicitly so that the same automatic curvature limit
        // does not impose nearly identical wall meshes on the first two tiers.
        mesh.feature("size").set("hcurve",0.8);
        if(config.containsKey("sweep_ny")) {
            // Span-aligned layers keep the full 3D solve and the physical roller faces.
            var face=mesh.create("xz",hasPipe?"FreeTri":"Map");
            face.selection().geom(GEOM,2); face.selection().set(sides[2]);
            String[] topEdge={"-inf","inf","-Ly/2-tol_b","-Ly/2+tol_b","Hs-tol_b","Hs+tol_b"};
            if(hasPipe) {
                var rim=face.create("rimsize","Size"); rim.selection().geom(GEOM,1);
                rim.selection().set(boxDim(1,"rim","xc-R-tol_b","xc+R+tol_b","-Ly/2-tol_b","-Ly/2+tol_b","zc-R-tol_b","zc+R+tol_b"));
                size(rim,wall);
                var mudSize=face.create("mudsize","Size"); mudSize.selection().geom(GEOM,1);
                mudSize.selection().set(boxDim(1,"mudedge",topEdge)); size(mudSize,topSize);
            } else {
                var dx=face.create("nx","Distribution");
                dx.selection().geom(GEOM,1); dx.selection().set(boxDim(1,"mudedge",topEdge));
                dx.set("numelem",Integer.parseInt(config.getProperty("sweep_nx")));
                var dz=face.create("nz","Distribution"); dz.selection().geom(GEOM,1);
                dz.selection().set(boxDim(1,"vertical","-Lx/2-tol_b","-Lx/2+tol_b","-Ly/2-tol_b","-Ly/2+tol_b","-inf","inf"));
                dz.set("numelem",Integer.parseInt(config.getProperty("sweep_nz")));
            }
            var sweep=mesh.create("sweep","Sweep"); sweep.selection("sourceface").set(sides[2]);
            sweep.selection("targetface").set(sides[3]);
            var layers=sweep.create("layers","Distribution"); layers.selection().geom(GEOM,3); layers.selection().all();
            layers.set("numelem",Integer.parseInt(config.getProperty("sweep_ny")));
            mesh.create("tet","Convert"); mesh.run();
            return mesh.getNumElem("tet");
        }
        var ft=mesh.create("tet","FreeTet");
        if(hasPipe) {var ws=ft.create("wallsize","Size"); ws.selection().geom(GEOM,2); ws.selection().set(pipe); size(ws,wall);}
        var ts=ft.create("topsize","Size"); ts.selection().geom(GEOM,2); ts.selection().set(top); size(ts,topSize);
        mesh.run(); return mesh.getNumElem("tet");
    }

    private double[][] points(String file) throws IOException {
        Path path=WORK.resolve(file);
        int n=(int)(Files.size(path)/24); double[][] pts=new double[3][n];
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            for(int j=0;j<n;j++) for(int d=0;d<3;d++) pts[d][j]=in.readDouble();
        }
        return pts;
    }

    private void checkDarcyBalance() {
        // The linear test function vanishes at the pressure-prescribed mudline.
        // The other surfaces have natural zero flux. Terms are in m^3/s.
        String rate = transientCase ? "storage*mesh.dt(p)+alphaB*mesh.dt(solid.evol)-Qliq/rho_w"
                                    : "i*om*(storage*p+alphaB*solid.evol)";
        String mass = "("+rate+")*(1-z/Hs)";
        String flux = "-Kfield*pZ/(gamma_w*Hs)";
        var check=m.result().numerical().create("balance","Global");
        check.set("expr",new String[]{
            "intsoil(dl.g)/intsoil(1)",
            "intsoil(abs(dl.kappaXX/dl.mu-Kfield/gamma_w))/intsoil(Kfield/gamma_w)",
            "intsoil(abs(dl.Sp-storage))/intsoil(storage)",
            "abs(intsoil("+mass+"+("+flux+")))",
            "intsoil(abs("+mass+")+abs("+flux+"))"
        });
        double[][][] values=check.getData();
        double[] max=new double[values.length];
        for(int j=0;j<max.length;j++)
            for(double[] time:values[j]) max[j]=Math.max(max[j],Math.abs(time[0]));
        double residual=max[3]/max[4];
        System.out.printf(Locale.US,"DARCY_CHECK %s %s %.10g %.8g %.8g %.8g%n",tag,tier,max[0],max[1],max[2],residual);
        if(!(Math.abs(max[0]-9.81)<1e-10 && max[1]<1e-10 && max[2]<1e-12
             && Double.isFinite(residual))) throw new IllegalStateException("Darcy coefficient or balance evaluation failed");
    }

    private void exportValues(String file, String[] expr, boolean fields) throws IOException {
        String query=fields?"nodes":"probes";
        var ip=m.result().numerical().create(query,"Interp");
        ip.set("data","dset1"); ip.set("coorderr","on"); ip.setInterpolationCoordinates(points(query+".xyz"));
        ip.set("expr",expr);
        double[][][] real=ip.getData(), imag=(transientCase||!fields)?null:ip.getImagData();
        int nt=transientCase?Integer.parseInt(config.getProperty("nt")):1;
        int[] selected=transientCase && fields ? Arrays.stream(config.getProperty("indices").split(" ")).mapToInt(i->Integer.parseInt(i)-1).toArray()
            : java.util.stream.IntStream.range(0,nt).toArray();
        if(real[0].length!=nt) throw new IllegalStateException("Unexpected frames "+real[0].length);
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(WORK.resolve(file))))) {
            for(int e=0;e<expr.length;e++) for(int t:selected) for(int j=0;j<real[e][t].length;j++) {
                double a=real[e][t][j], b=imag==null?0:imag[e][t][j];
                if(!Double.isFinite(a)||!Double.isFinite(b)) throw new IllegalStateException("Invalid "+query+" at "+j);
                out.writeDouble(a); if(imag!=null) out.writeDouble(b);
            }
        }
    }

    private void export() throws IOException {
        exportValues("fields.bin",new String[]{"G0/P0*u","G0/P0*v","G0/P0*w","p/P0"},true);
        exportValues("probes.bin",new String[]{transientCase?(hasPipe?"p/98.1":"p/1000"):"abs(p)/1000"},false);
        if(transientCase) {
            var g=m.result().numerical().create("diagnostics","Global");
            g.set("expr",new String[]{"t","minsoil(G_eff/G0)"});
            double[][][] values=g.getData();
            try(PrintWriter out=new PrintWriter(Files.newBufferedWriter(WORK.resolve("times.csv")))) {
                for(int t=0;t<values[0].length;t++) out.println(values[0][t][0]+","+values[1][t][0]);
            }
        }
        if(hasPipe) {
            var fix=m.result().numerical().create("pipecheck","Global");
            fix.set("expr","maxpipe(sqrt(abs(u)^2+abs(v)^2+abs(w)^2))");
            double fixed=0;
            for(double[] frame:fix.getData()[0]) fixed=Math.max(fixed,frame[0]);
            if(!(fixed<1e-11)) throw new IllegalStateException("Pipe displacement = "+fixed);
            System.out.println("PIPE_TRACE_MAX_M "+tag+" "+tier+" "+fixed);
        }
    }

    private void execute() throws IOException {
        System.out.println("START_ROW "+tag+" "+tier);
        parameters(); geometry(); constitutive(); physics();
        var step=m.study().create("std1").create(transientCase?"time":"phasor",transientCase?"Transient":"Stationary");
        if(transientCase) { step.set("tlist",config.getProperty("times")); step.set("rtol","0.001"); step.set("usertol",true); }
        if(!step.solveFor("/multiphysics/poro")) throw new IllegalStateException("Inactive Biot coupling");
        System.out.println("ACTIVE_COUPLING "+tag+" "+tier+" true");
        long a=System.nanoTime(); int elements=mesh(); long b=System.nanoTime();
        if(transientCase) {
            m.study("std1").createAutoSequences("sol");
            var ts=m.sol("sol1").feature("t1");
            ts.set("timemethod","bdf"); ts.set("maxorder",2); ts.set("tstepsbdf","strict");
            ts.set("maxstepconstraintbdf","const"); ts.set("maxstepbdf","dt_step");
            m.sol("sol1").runAll();
        } else m.study("std1").run(); long c=System.nanoTime();
        int dofs=m.sol("sol1").getSize()[0];
        checkDarcyBalance(); export(); long d=System.nanoTime();
        System.out.printf(Locale.US,"TIMING_ROW %s %s %d %d %.6f %.6f %.6f%n",tag,tier,elements,dofs,
                          (b-a)*1e-9,(c-b)*1e-9,(d-c)*1e-9);
    }

    public static void main(String[] args) throws Exception {
        new LiteratureBiot().execute();
        System.out.println("SUITE_COMPLETE");
    }
}
