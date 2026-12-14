import com.comsol.model.*;
import com.comsol.model.physics.*;
import com.comsol.model.util.ModelUtil;
import java.io.*;
import java.nio.file.*;
import java.util.*;

/** Native 3D Biot finite element benchmark. Run through launch.py. */
public class TimeTrench {
    private static Path ROOT, WORK;
    private static final String[] TIERS = {"c","m","f","x","xx"};
    private static final double[] BULK={.255,.18,.127,.09,.064}, WALL={.046,.0325,.023,.0162,.0115}, TOP={.16,.113,.08,.056,.04};
    private static final int[] LAYERS={4,6,9,13,18};
    private static final String COMP = "comp1", GEOM = "geom1";
    private final String tag, tier;
    private final boolean transientCase;
    private final Properties config = new Properties();
    private final Model m;
    private final int level;
    private int[] pipe, bottom, top, sides;

    private TimeTrench(String caseTag, String meshTier) throws IOException {
        tag = caseTag; tier = meshTier; level = Arrays.asList(TIERS).indexOf(tier);
        try (InputStream in = Files.newInputStream(WORK.resolve("inputs/" + tag + ".properties"))) {
            config.load(in);
        }
        transientCase = config.getProperty("regime").startsWith("time");
        m = ModelUtil.create("Biot");
        m.modelPath(ROOT.toString());
        m.label(config.getProperty("case_id") + " (" + tier + ")");
        m.component().create(COMP, true);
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
            param("gamma_sub","gamma_sub","[N/m^3]"); param("sig_floor","sigma_v0_min_pa","[Pa]");
            param("ru_max","max_damage_ru",""); param("a_soft","softening_alpha","");
            param("csr_rate","csr_rate",""); param("csr_half","csr_half","");
            param("n_per","steps_per_wave",""); param("n_step","n_steps","");
            m.param().set("dt_step","T0/n_per");
        }
    }

    private int[] box(String name, String... limits) {
        m.component(COMP).selection().create(name, "Box");
        var s = m.component(COMP).selection(name);
        s.set("entitydim",2); s.set("condition","inside");
        String[] props = {"xmin","xmax","ymin","ymax","zmin","zmax"};
        for (int i=0; i<6; ++i) s.set(props[i],limits[i]);
        return s.entities(2);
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
        var c = g.create("cyl","Cylinder");
        c.set("r","R"); c.set("h","Ly"); c.set("axis",new int[]{0,1,0});
        c.set("pos",new String[]{"xc","-Ly/2","zc"});
        var d = g.create("soil","Difference");
        d.selection("input").set("blk"); d.selection("input2").set("cyl"); g.run();
        m.param().set("tol_b","1e-6[m]");
        bottom=box("bottom","-inf","inf","-inf","inf","-tol_b","tol_b");
        top=box("mud","-inf","inf","-inf","inf","Hs-tol_b","Hs+tol_b");
        pipe=box("pipeb","xc-R-tol_b","xc+R+tol_b","-inf","inf","zc-R-tol_b","zc+R+tol_b");
        int[] xm=box("xm","-Lx/2-tol_b","-Lx/2+tol_b","-inf","inf","-inf","inf");
        int[] xp=box("xp","Lx/2-tol_b","Lx/2+tol_b","-inf","inf","-inf","inf");
        int[] ym=box("ym","-inf","inf","-Ly/2-tol_b","-Ly/2+tol_b","-inf","inf");
        int[] yp=box("yp","-inf","inf","Ly/2-tol_b","Ly/2+tol_b","-inf","inf");
        if(bottom.length!=1 || top.length!=1 || xm.length!=1 || xp.length!=1 ||
           ym.length!=1 || yp.length!=1 || pipe.length==0) throw new IllegalStateException("Empty/ambiguous face selection");
        sides=new int[]{xm[0],xp[0],ym[0],yp[0]};
        Set<Integer> faces=new HashSet<>();
        for(int[] group:new int[][]{bottom,top,pipe,sides})
            for(int face:group) if(!faces.add(face)) throw new IllegalStateException("Overlapping faces");
        if(faces.size()!=g.getNBoundaries()) throw new IllegalStateException("Unclassified boundary");
        System.out.printf("BOUNDARIES %s %s bottom=%s mud=%s pipe=%s rollers=%s%n",tag,tier,
                Arrays.toString(bottom),Arrays.toString(top),Arrays.toString(pipe),Arrays.toString(sides));
    }

    private void constitutive() {
        var k=m.func().create("klog","Interpolation");
        k.set("source","file"); k.set("struct","grid");
        k.set("filename",ROOT.resolve(config.getProperty("log10k_grid_file")).toString());
        k.set("funcs",new String[][]{{"klog","1"}});
        k.set("interp","linear"); k.set("extrap","const"); k.set("argunit",new String[]{"m","m","m"});
        k.set("fununit","1"); k.importData();
        var v=m.component(COMP).variable().create("var1");
        v.set("Kfield","10^klog(x,y,z)*1[m/s]");
        if (transientCase) {
            v.set("p_mud","P0*0.5*(1-cos(pi*min(1,t/T0)))*(0.82+0.24*sin(om*t/16)+0.12*sin(om*t/7))*sin(om*t-kx*x-ky*y)");
            v.set("sig_v0","max(gamma_sub*(Hs-z),sig_floor)");
            v.set("G_eff","G0*(1-a_soft*ru)");
            v.set("tau2","G_eff^2*(2*((uX-solid.evol/3)^2+(vY-solid.evol/3)^2+(wZ-solid.evol/3)^2)+(uY+vX)^2+(uZ+wX)^2+(vZ+wY)^2)");
            v.set("CSR2","tau2/max(0.25*sig_v0,sig_v0-0.45*max(p,0[Pa]))^2");
            v.set("ru_rhs","(csr_rate/T0)*(CSR2/(csr_half+CSR2))*(ru_max-ru)");
            v.set("Qliq","rho_w*storage*sig_v0*ru_rhs");
        } else {
            v.set("p_mud","P0*exp(-i*(kx*x+ky*y))"); v.set("G_eff","G0");
        }
    }

    private void physics() {
        var cp=m.component(COMP);
        Physics s=cp.physics().create("solid","SolidMechanics",GEOM);
        s.prop("StructuralTransientBehavior").set("StructuralTransientBehavior","Quasistatic");
        s.prop("ShapeProperty").set("order_displacement",tier.startsWith("p2")?"2":"1");
        var le=s.feature("lemm1");
        le.set("E_mat","userdef"); le.set("E","2*G_eff*(1+nu0)");
        le.set("nu_mat","userdef"); le.set("nu","nu0"); le.set("rho_mat","userdef"); le.set("rho","2000[kg/m^3]");
        s.create("fixbot","Fixed",2).selection().set(bottom); s.create("fixpipe","Fixed",2).selection().set(pipe);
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
        dl.prop("ShapeProperty").set("order_pressure","1");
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
        var pipeMax=cp.cpl().create("maxpipe","Maximum");
        pipeMax.selection().geom(GEOM,2); pipeMax.selection().set(pipe);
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
        var mesh=m.component(COMP).mesh().create("mesh1");
        mesh.feature("size").set("custom","on"); mesh.feature("size").set("hmax",BULK[level]);
        mesh.feature("size").set("hmin",WALL[level]/3); mesh.feature("size").set("hgrad",1.35);
        // Set curvature explicitly so that the same automatic curvature limit
        // does not impose nearly identical wall meshes on the first two tiers.
        mesh.feature("size").set("hcurve",0.8);
        var face=mesh.create("xz","FreeTri");
        face.selection().geom(GEOM,2); face.selection().set(sides[2]);
        var rim=face.create("rimsize","Size"); rim.selection().geom(GEOM,1);
        rim.selection().set(boxDim(1,"rim","xc-R-tol_b","xc+R+tol_b","-Ly/2-tol_b","-Ly/2+tol_b","zc-R-tol_b","zc+R+tol_b"));
        size(rim,WALL[level]);
        var mudSize=face.create("mudsize","Size"); mudSize.selection().geom(GEOM,1);
        mudSize.selection().set(boxDim(1,"mudedge","-inf","inf","-Ly/2-tol_b","-Ly/2+tol_b","Hs-tol_b","Hs+tol_b")); size(mudSize,TOP[level]);
        var sweep=mesh.create("sweep","Sweep"); sweep.selection("sourceface").set(sides[2]);
        sweep.selection("targetface").set(sides[3]);
        var layers=sweep.create("layers","Distribution"); layers.selection().geom(GEOM,3); layers.selection().all();
        layers.set("numelem",LAYERS[level]);
        mesh.run(); return mesh.getNumElem("prism");
    }

    private double[][] points() throws IOException {
        Path path=WORK.resolve("inputs/"+tag+".xyz");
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

    private void export() throws IOException {
        var ip=m.result().numerical().create("query","Interp");
        ip.set("data","dset1"); ip.set("coorderr","on"); ip.setInterpolationCoordinates(points());
        ip.set("expr",new String[]{"u","v","w","p","ru"});
        double[][][] real=ip.getData(), imag=transientCase?null:ip.getImagData();
        int nt=Integer.parseInt(config.getProperty("n_steps"))+1;
        if(real[0].length!=nt) throw new IllegalStateException("Unexpected frames: "+real[0].length);
        Path raw=WORK.resolve("raw/"+tag+"_"+tier+".bin");
        Path tmp=raw.resolveSibling(raw.getFileName()+".part");
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(tmp)))) {
            for(int e=0;e<5;e++) for(int t=0;t<nt;t++) for(int j=0;j<real[e][t].length;j++){
                double a=real[e][t][j], b=transientCase?0:imag[e][t][j];
                if(!Double.isFinite(a)||!Double.isFinite(b)) throw new IllegalStateException("Invalid Interp at point "+j);
                out.writeDouble(a); if(!transientCase)out.writeDouble(b);
            }
        }
        if(transientCase) {
            var g=m.result().numerical().create("diagnostics","Global");
            g.set("expr",new String[]{"t","minsoil(G_eff/G0)"});
            double[][][] values=g.getData();
            try(PrintWriter out=new PrintWriter(Files.newBufferedWriter(WORK.resolve("raw/"+tag+"_"+tier+"_history.csv")))) {
                out.println("t_s,min_G_over_G0");
                for(int t=0;t<nt;t++) out.println(values[0][t][0]+","+values[1][t][0]);
            }
        }
        var fix=m.result().numerical().create("pipecheck","Global");
        fix.set("expr","maxpipe(sqrt(abs(u)^2+abs(v)^2+abs(w)^2))");
        double fixed=0;
        for(double[] frame:fix.getData()[0]) fixed=Math.max(fixed,frame[0]);
        if(!(fixed<1e-11)) throw new IllegalStateException("Pipe displacement = "+fixed);
        System.out.println("PIPE_TRACE_MAX_M "+tag+" "+tier+" "+fixed);
        Files.move(tmp,raw,StandardCopyOption.REPLACE_EXISTING);
    }

    private void execute() throws IOException {
        System.out.println("START_ROW "+tag+" "+tier);
        parameters(); geometry(); constitutive(); physics();
        var step=m.study().create("std1").create(transientCase?"time":"phasor",transientCase?"Transient":"Stationary");
        if(transientCase) { step.set("tlist","range(0,dt_step,n_step*dt_step)"); step.set("rtol","0.0001"); step.set("usertol",true); }
        if(!step.solveFor("/multiphysics/poro")) throw new IllegalStateException("Inactive Biot coupling");
        System.out.println("ACTIVE_COUPLING "+tag+" "+tier+" true");
        long a=System.nanoTime(); int elements=mesh(); long b=System.nanoTime();
        m.study("std1").createAutoSequences("sol");
        var ts=m.sol("sol1").feature("t1");
        ts.set("timemethod","bdf"); ts.set("tstepsbdf","manual"); ts.set("bdforder","2");
        ts.set("timestepbdf","dt_step"); try { ts.set("initialstepfractionbdf-2",1.); } catch(Exception e) { System.out.println("default ramp"); }
        System.out.println("SOLVER "+Arrays.toString(ts.feature().tags()));
        ts.feature().remove("se1"); var fc=ts.create("fcnew","FullyCoupled"); fc.set("linsolver","d1"); m.sol("sol1").runAll();
        long c=System.nanoTime();
        int dofs=m.sol("sol1").getSize()[0];
        export(); checkDarcyBalance(); long d=System.nanoTime();
        m.result().numerical().remove("query");
        m.label("TimeTrench_" + tier + ".mph");
        m.save(WORK.resolve("models/Trench_"+tier+".mph").toString());
        System.out.printf(Locale.US,"TIMING_ROW %s %s %d %d %.6f %.6f %.6f%n",tag,tier,elements,dofs,
                          (b-a)*1e-9,(c-b)*1e-9,(d-c)*1e-9);
    }

    public static void main(String[] args) throws Exception {
        Properties job=new Properties();
        try(Reader in=Files.newBufferedReader(Paths.get("work/job.properties"))) { job.load(in); }
        ROOT=Paths.get(job.getProperty("root")); WORK=Paths.get(job.getProperty("work"));
        for(String tag:job.getProperty("cases").split(",")) for(String tier:job.getProperty("tiers").split(",")) {
            new TimeTrench(tag,tier).execute();
            ModelUtil.remove("Biot");
        }
        System.out.println("SUITE_COMPLETE");
    }
}



