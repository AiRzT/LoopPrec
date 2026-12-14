import com.comsol.model.*;
import com.comsol.model.util.ModelUtil;
import java.io.*;
import java.nio.file.*;
import java.util.*;

/** Read-only postprocessing of the saved native solutions. */
public class SoilAverages {
    public static void main(String[] args) throws Exception {
        Properties job=new Properties();
        try(Reader in=Files.newBufferedReader(Paths.get("jobs.properties"))) {job.load(in);}
        Path root=Paths.get(job.getProperty("root"));
        for (String item:job.getProperty("cases").split(",")){
            String[] bits=item.split(":");
            String name=bits[0], tier=bits[1];
            int spw=Integer.parseInt(bits[2]);
            Path model=root.resolve(name+"/work/models/Trench_"+tier+".mph");
            System.out.println("OPEN "+name);
            var m=ModelUtil.loadCopy("Biot",model.toString());
            var g=m.result().numerical().create("averages","Global");
            g.set("data","dset1");
            String[] expr={"t","intsoil(1)","intsoil(ru)/intsoil(1)","intsoil(G_eff/G0)/intsoil(1)",
                "intsoil(p)/intsoil(1)","intsoil(u)/intsoil(1)","intsoil(v)/intsoil(1)","intsoil(w)/intsoil(1)",
                "sqrt(intsoil(ru^2)/intsoil(1))","sqrt(intsoil(p^2)/intsoil(1))","sqrt(intsoil(u^2+v^2+w^2)/intsoil(1))"};
            g.set("expr",expr);
            int[] idx=new int[65];
            for(int i=0;i<65;i++)idx[i]=1+i*spw;
            try {g.set("innerinput","manual");} catch(Exception ignored) {}
            g.set("solnum",idx);
            double[][][] values=g.getData();
            System.out.println("NT "+values[0].length);
            if(values[0].length!=65 && values[0].length!=64*spw+1)throw new IllegalStateException("Unexpected frame count");
            try(PrintWriter out=new PrintWriter(Files.newBufferedWriter(root.resolve(name+"_global.csv")))){
                out.println("wave,t_s,vol_m3,D_mean,G_over_G0_mean,p_mean_Pa,u_mean_m,v_mean_m,w_mean_m,D_rms,p_rms_Pa,disp_rms_m");
                for(int i=0;i<65;++i){
                    int j=values[0].length==65?i:i*spw;
                    out.print(i);
                    for(int e=0;e<expr.length;e++){
                        double a=values[e][j][0];
                        if(!Double.isFinite(a))throw new IllegalStateException("Nonfinite "+i+" "+e);
                        out.print(","+a);
                    }
                    out.println();
                }
            }
            ModelUtil.remove("Biot");
            System.out.println("DONE "+name);
        }
        System.out.println("COMPLETE");
    }
}
