"""Paired pressure and displacement errors for the same four K=20 solves."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import colors
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
import paper_palette as p
from plot_primary_fields import MM, DPI, STYLE, OUT, colorbar

def main():
    data=np.load(Path(__file__).parent/"figure_data/ablation_fields.npz")
    x,y,z=[data[k+"_nodes"] for k in "xyz"]
    soil=data["mask"]
    # First sampled section on the positive side of midspan. No y averaging.
    j=np.searchsorted(y,0.)
    print("Section y =",y[j], "m, volume samples",soil.sum())
    assert soil.sum()==6072 and int(data["steps"])==20
    fig=plt.figure(figsize=(180*MM,139*MM))
    titles=["Pore pressure","Displacement"]
    scales=[(p.DEVIATION,colors.PowerNorm(.5,0,.30),[0,.02,.08,.18,.30],r"$|\Delta p|/P_0$"),
            (p.DISPLACEMENT.reversed(),colors.PowerNorm(.5,0,5),[0,.2,.8,1.8,3.2,5],r"$\|\Delta\mathbf{u}\|_2$  ($\mu$m)")]
    for c,h in enumerate(titles):
        fig.text(.28+.477*c,.97,h,weight="bold",size=11.5,ha="center",va="center")
    methods=[("full","LoopPrec with FGMRES"),("nofilm","Without material modulation"),
             ("minres","One direction per step"),("jacobi","Jacobi with FGMRES")]
    for i,(key,desc) in enumerate(methods):
        top=.93-i*.192
        fig.text(.006,top-.027,"abcd"[i],size=12.5,va="center",weight="bold")
        fig.text(.045,top-.028,desc,fontsize=10.5,va="center")
        for col,(field,metric) in enumerate([("q","q_pct"),("uvw","disp_pct")]):
            val=lambda tag: np.stack([data[tag+"_"+f] for f in field])
            ref=val("comsol")
            err=np.linalg.norm(val(key)-ref,axis=0)
            E=100*np.linalg.norm(err[soil])/np.linalg.norm(ref[:,soil])
            assert abs(E-float(data[key+"_"+metric]))<1e-5
            if col: err*=1e6*float(data["p0_pa"])/float(data["G0_pa"])
            cmap,norm=scales[col][:2]
            assert err[soil].max()<norm.vmax
            print(key,metric,"volume E",E,"median",np.median(err[soil]),"max",err[soil].max())
            left=.059+col*.477
            fig.text(left+.426,top-.028,r"$E$ = "+f"{E:.2f}%",ha="right",va="center",
                     fontsize=10.2, color=p.DEEP if col else p.CLAY)
            ax=fig.add_axes([left,top-.159,.426,.106])
            # Display interpolation excludes pipe-interior samples. The input
            # plane contains 32 x 16 samples on a stretched grid.
            mask=soil[:,j,:]
            values=np.stack([np.where(mask,err[:,j,:],0.),mask],axis=-1)
            xs,zs=np.meshgrid(np.linspace(x[0],x[-1],650),np.linspace(z[0],z[-1],118))
            f,w=RegularGridInterpolator((z,x),values)((zs,xs)).transpose(2,0,1)
            m=np.divide(f,w,out=np.zeros_like(f),where=w>0)
            ax.imshow(m,extent=(x[0],x[-1],z[0],z[-1]),origin="lower",interpolation="nearest",
                      norm=norm,cmap=cmap,aspect="equal")
            ax.add_patch(plt.Circle((data["xc"],data["zc"]),data["pipe_radius"],
                                    fc="white",ec=p.INK,lw=.65))
            for s in ax.spines.values():
                s.set_linewidth(.45);s.set_color(p.EDGE)
            ax.tick_params(labelsize=8.8,length=2,pad=2,width=.6,labelbottom=i==3)
            ax.set_xticks([-1.6,-.8,0,.8,1.6],["−1.6","−0.8","0","0.8","1.6"])
            ax.set_yticks([0,.58] if col==0 else [],["0","0.58"] if col==0 else [])
            if col==0:ax.text(-.066,.50,"$z$",transform=ax.transAxes,size=9,ha="center",va="center")
            if i==3:ax.set_xlabel("$x$ (m)",size=9.2,labelpad=1.4)
    for k,scale in enumerate(scales):
        colorbar(fig,[.082+.477*k,.055,.378,.019],*scale,fmt="%g")
    fig.savefig(OUT/"ablation_fields.pdf",dpi=DPI)
    plt.close(fig)

if __name__=="__main__":
    with plt.rc_context(STYLE):main()
