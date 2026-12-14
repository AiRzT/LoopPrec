import com.comsol.model.*;
import com.comsol.model.physics.*;
import com.comsol.model.util.ModelUtil;
import java.nio.file.*;
import java.io.*;
import java.util.Locale;

/** Yang no-pipe box. The wave and material are y-invariant, transverse displacement zero.
 * The 2D coordinates are physical (x,z). The top has unit pressure and normal traction. */
public class YangBiot {
    static Model m;
    static String c="comp1",g="geom1";
    static int edge(String id,String a,String b,String f,String h) {
        var sel=m.component(c).selection().create(id,"Box");
        sel.set("entitydim",1);sel.set("condition","inside");
        sel.set("xmin",a);sel.set("xmax",b);sel.set("ymin",f);sel.set("ymax",h);
        int[] e=sel.entities(1);
        if(e.length!=1) throw new IllegalStateException(id);
        return e[0];
    }
    static void build(double maxh){
        m=ModelUtil.create("Yang");
        m.component().create(c,true);
        var cp=m.component(c);
        var geo=cp.geom().create(g,2);
        var r=geo.create("r","Rectangle");
        r.set("size",new double[]{4.,.60}); r.set("pos",new double[]{-2.,0.});geo.run();
        int bot=edge("bot","-inf","inf","-0.00001","0.00001");
        int top=edge("mud","-inf","inf","0.59999","0.60001");
        int left=edge("left","-2.00001","-1.99999","-inf","inf");
        int right=edge("right","1.99999","2.00001","-inf","inf");
        m.param().set("T0","1[s]");m.param().set("kx","1[1/m]");m.param().set("freq0","1/T0");
        m.param().set("G0","1e7[Pa]");m.param().set("nu0","0.3");
        m.param().set("rho_w","1000[kg/m^3]");m.param().set("gamma_w","9810[N/m^3]");
        m.param().set("storage","0.40*(1/2.2e9+0.008/(101325+9810*0.60))*1[1/Pa]");
        m.param().set("Kfield","9.6e-5[m/s]");m.param().set("alphaB","1");
        var vr=cp.variable().create("wavefield");
        vr.set("p_mud","1[Pa]*exp(-i*kx*x)");
        Physics s=cp.physics().create("solid","SolidMechanics",g);
        s.prop("StructuralTransientBehavior").set("StructuralTransientBehavior","Quasistatic");
        s.prop("ShapeProperty").set("order_displacement","2");
        var le=s.feature("lemm1");
        le.set("E_mat","userdef");le.set("E","2*G0*(1+nu0)");
        le.set("nu_mat","userdef");le.set("nu","nu0");le.set("rho_mat","userdef");le.set("rho","2000[kg/m^3]");
        s.create("bottom","Fixed",1).selection().set(new int[]{bot});
        s.create("rollers","Roller",1).selection().set(new int[]{left,right});
        var load=s.create("wave","BoundaryLoad",1);load.selection().set(new int[]{top});
        load.set("FperArea",new String[]{"0","-p_mud","0"});
        Physics dl=cp.physics().create("dl","PorousMediaFlowDarcy",g);
        dl.featureInfo("info").set("dl.g",new String[]{"gamma_w/rho_w"});
        dl.prop("PhysicalModelProperty").set("pref","0[Pa]");
        dl.prop("EquationForm").set("form","Frequency");
        dl.prop("EquationForm").set("freq_src","userdef");dl.prop("EquationForm").set("freq","freq0");
        dl.prop("ShapeProperty").set("order_pressure","2");
        var pm=dl.feature("porous1");
        pm.set("storageModelType","userdef");pm.set("Sp","storage");pm.set("permeabilityModelType","conductivity");
        var matrix=pm.feature("pm1");matrix.set("permeabilityModelType","conductivity");
        matrix.set("K","Kfield");matrix.set("epsilon_mat","userdef");matrix.set("epsilon","0.4");
        var water=pm.feature("fluid1");water.set("rho_mat","userdef");water.set("rho","rho_w");
        water.set("mu_mat","userdef");water.set("mu","1e-3[Pa*s]");
        var pr=dl.create("wavep","Pressure",1);pr.selection().set(new int[]{top});pr.set("p0","p_mud");
        var src=dl.create("source","MassSource",2);src.selection().all();
        src.set("Qm","-rho_w*i*2*pi*freq0*alphaB*solid.evol");
        var coupling=cp.multiphysics().create("poro","PoroelasticCoupling",2);
        coupling.selection().all();coupling.set("alphaB_mat","userdef");coupling.set("alphaB","alphaB");
        coupling.set("pfref_src","root.comp1.dl.pref");
        cp.cpl().create("intsoil","Integration").selection().all();
        var step=m.study().create("std1").create("phasor","Stationary");
        if(!step.solveFor("/multiphysics/poro")) throw new IllegalStateException("inactive poro");
        var mesh=cp.mesh().create("mesh1");
        mesh.feature("size").set("custom","on");mesh.feature("size").set("hmax",maxh);
        mesh.feature("size").set("hmin",maxh/6);mesh.feature("size").set("hgrad",1.3);
        mesh.create("tri","FreeTri");mesh.run();
        System.out.println("ELEMENTS "+mesh.getNumElem("tri"));
    }
    static void run(String name,double size) throws Exception {
        build(size);
        {
            String[] waves={/*WAVES*/};
            if(waves.length!=45) throw new IllegalStateException("Run batch.py to compile the wave table");
            for(String line:waves){
                String[] a=line.split(",");
                m.param().set("T0",a[1]+"[s]");m.param().set("kx","2*pi/("+a[2]+"[m])");
                m.study("std1").run();
                if(a[0].equals("1")){
                    var ip=m.result().numerical().create("query","Interp");
                    ip.set("data","dset1");ip.set("coorderr","on");
                    ip.setInterpolationCoordinates(new double[][]{{0.,0.,0.},{.54,.51,.45}});
                    ip.set("expr",new String[]{"p/1[Pa]"});
                    var b=m.result().numerical().create("balance","Global");
                    String mass="i*2*pi*freq0*(storage*p+solid.evol)*(1-y/0.6[m])";
                    String flux="-Kfield*pY/(gamma_w*0.6[m])";
                    b.set("expr",new String[]{"intsoil(abs(dl.Sp-storage))/intsoil(storage)",
                        "intsoil(abs(dl.kappaXX/dl.mu-Kfield/gamma_w))/intsoil(Kfield/gamma_w)",
                        "abs(intsoil("+mass+"+("+flux+")))/intsoil(abs("+mass+")+abs("+flux+"))"});
                }
                var probe=m.result().numerical("query");
                var re=probe.getData()[0][0];var im=probe.getImagData()[0][0];
                var b=m.result().numerical("balance").getData();
                if(!(b[0][0][0]<1e-9 && b[1][0][0]<1e-9 && b[2][0][0]<1e-5))throw new ArithmeticException("balance "+b[0][0][0]+" "+b[1][0][0]+" "+b[2][0][0]);
                for(int j=0;j<3;j++){
                    if(!Double.isFinite(re[j]+im[j]))throw new ArithmeticException();
                    System.out.printf(Locale.US,"PROBE_%s,%s,%d,%.16g,%.16g,%d,%.5g%n",name,a[0],new int[]{6,9,15}[j],re[j],im[j],m.sol("sol1").getSize()[0],b[2][0][0]);
                }
                System.out.println("SOLVED "+name+" "+a[0]+" "+re[0]+" "+im[0]);
            }
        }
        ModelUtil.remove("Yang");
    }
    public static void main(String[] args)throws Exception{
        run("medium",.05);run("fine",.025);System.out.println("YANG_COMPLETED");
    }
}
