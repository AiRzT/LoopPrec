"""Plot the 24 fields in six complete comparisons at the common COMSOL comparison points."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, colors
import paper_palette as pal

HERE=Path(__file__).resolve().parent
with (HERE.parent/"noem_replay/results/vs_comsol.csv").open(encoding="utf-8-sig") as f:
    rows={(r["case"],r["method"]):r for r in csv.DictReader(f)}
saved=np.load(HERE/"figure_data/noem_fields.npz")
plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8.7,
    "axes.linewidth":.38, "axes.edgecolor":pal.EDGE, "text.color":pal.INK,
    "xtick.major.size":2,"ytick.major.size":2,"ytick.major.width":.5})
heat=[
    ("fig4b","One hole\nLoad A",-2,.6),("fig4c","One hole\nLoad B",-.9,.9),
    ("fig5b","Nine holes",-3,9),("heat_100","100 holes",-4,10)]
flow=[
    ("flow_b","Variable\npermeability",-.5,2.5),
    ("flow_e","Nonlinear\npermeability",2,7)]
def draw(group,is_heat):
    # All rows have a square physical region, with increasing y upwards.
    # Each row has exactly one scalar mapping and one set of isolines.
    height=5.94 if is_heat else 3.266
    fig=plt.figure(figsize=(6.35,height))
    columns=[1.08,2.265,3.45,4.635]
    side=1.064
    labels=["COMSOL","Public NOEM","Retrained\nNOEM","Scalar LoopPrec\n+ LBR"]
    for x,title in zip(columns,labels):
        fig.text((x+side/2)/6.35,1-.267/height,title,ha='center',va='center',weight='bold',
                 fontsize=8.15,linespacing=1.09)
    fig.text(.021,1-.273/height,"Temperature" if is_heat else "Pressure",ha="left",va="center",
             fontsize=8.6,weight="bold")
    count=0
    for i,(case,label,lower,upper) in enumerate(group):
        array=saved[case]
        assert np.nanmin(array)>=lower-1e-8 and np.nanmax(array)<=upper+1e-8
        if lower<0:
            norm=colors.TwoSlopeNorm(0.,lower,upper)
            cmap=pal.SIGNED
            ticks=[lower,0,upper]
        else:
            norm=colors.Normalize(lower,upper)
            cmap=pal.AMPLITUDE
            ticks=[lower,(lower+upper)/2,upper]
        y=height-1.67-i*1.337
        fig.text(.019,(y+side*.5)/height,label,ha="left",va="center",fontsize=8.4,linespacing=1.28)
        for col,(x,v) in enumerate(zip(columns,array)):
            ax=fig.add_axes([x/6.35,y/height,side/6.35,side/height])
            ax.set_xticks([]);ax.set_yticks([])
            if col:
                key=["NOEM_public", "NOEM_HC_new" if is_heat else "NOEM_weights","loop_lbr"][col-1]
                r=rows[case,key]
                assert int(r["solver_pass"])==1
                valid=np.isfinite(array[0])
                assert np.array_equal(np.isfinite(v),valid) and valid.sum()==int(r["samples"])
                err=100*np.linalg.norm((v-array[0])[valid])/np.linalg.norm(array[0][valid])
                assert np.isclose(err,float(r["rel_pct"]),rtol=1.e-8)
                ax.text(.5,-.051,f"{err:.4f}%",transform=ax.transAxes,
                        ha="center",va="top",fontsize=8.0,color=pal.INK)
            im=ax.imshow(v,origin="lower",cmap=cmap,norm=norm,interpolation="nearest" if is_heat else "bilinear",
                         interpolation_stage="data")
            # Identical physical contour levels across all converged fields in this row.
            levels=np.linspace(lower,upper,9)[1:-1]
            ax.contour(v,levels=levels,colors=[pal.INK],linewidths=.29,alpha=.47,linestyles="solid")
            ax.set_xlim(0,v.shape[1]-1);ax.set_ylim(0,v.shape[0]-1)
            count+=1
        cax=fig.add_axes([5.828/6.35,(y+.046)/height,.071/6.35,(side-.092)/height])
        cb=fig.colorbar(im,cax=cax,ticks=ticks)
        cb.ax.set_yticklabels([f"{num:g}".replace("-","−") for num in ticks])
        cb.ax.tick_params(pad=2.1,labelsize=7.7);cb.outline.set_visible(False)
    name="noem_heat" if is_heat else "noem_darcy"
    print(name,count,"solution fields verified")
    assert count==(16 if is_heat else 8)
    fig.savefig(HERE/"figures"/(name+".pdf"),dpi=460,metadata={"CreationDate":None})
    plt.close(fig)

if __name__=="__main__":
    draw(heat,True)
    draw(flow,False)
