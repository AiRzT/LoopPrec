"""Setup amortization in nine recorded series of five right-hand sides."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import paper_palette as pal

HERE = Path(__file__).resolve().parent
with (HERE.parent/"ncs_paper_compare"/"loads_per_matrix.csv").open(encoding="utf-8-sig") as stream:
    runs = list(csv.DictReader(stream))
periods = sorted(set(float(row["group"].split("_")[-1]) for row in runs))
counts = np.arange(1,6)
def aggregate(method):
    a=np.full((len(periods),5),np.nan)
    for row in runs:
        i=periods.index(float(row["group"].split("_")[-1]))
        j=int(row["n"])-1
        assert np.isnan(a[i,j])
        a[i,j]=float(row[method+"_setup_iterate_s"])
    assert np.isfinite(a).all() and a.shape == (9,5)
    return a
loop, amg = aggregate("lbr"), aggregate("amg")
assert ((loop<amg).sum(0)==[9,9,0,0,0]).all()
print("cumulative seconds",loop.sum(axis=0),amg.sum(axis=0))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.3,"pdf.fonttype":42,
                     "xtick.labelsize":8,"ytick.labelsize":8,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":pal.EDGE,"axes.linewidth":.65,
                     "xtick.major.size":2.7,"ytick.major.size":2.7,"text.color":pal.INK})
fig = plt.figure(figsize=(6.25,2.69))
ax=fig.add_axes([.092,.211,.362,.635])
paired=fig.add_axes([.60,.211,.365,.635])
fig.text(.01,.926,"(a)  Nine matrices combined",weight="bold",fontsize=9.4)
fig.text(.50,.926,"(b)  Times for individual matrices",weight="bold",fontsize=9.4)
for a in [ax,paired]:
    a.grid(axis="y",color=pal.FINE,alpha=.92,lw=.48)
    a.set_axisbelow(True)
    a.set(xlim=(.85,5.15),xticks=counts,xlabel="Loads per matrix")
for values,label,c,m,ls in [(loop,"LoopPrec + LBR",pal.TEAL,"o","-"),(amg,"Schur–AMG",pal.ROSE,"s","--")]:
    ax.plot(counts,values.sum(0),color=c,lw=1.6,ls=ls,marker=m,mfc=pal.MINT if c==pal.TEAL else pal.BLUSH,mec=c,ms=4.2,mew=.7,label=label)
ax.set(ylim=(0,25),yticks=[0,5,10,15,20,25],ylabel="Cumulative time (s)")
ax.legend(frameon=False,loc="upper left",fontsize=7.4,borderaxespad=.2)
paired.axhline(0,color=pal.INK,lw=.78)
delta=amg-loop
for j,xx in enumerate(counts):
    values=np.sort(delta[:,j])
    # Equal x offsets separate periods in a column. Vertical positions are unchanged.
    shifted=xx+np.linspace(-.115,.115,len(values))
    paired.scatter(shifted,values,c=pal.MINT if j<2 else pal.BLUSH,s=12,edgecolor=pal.TEAL if j<2 else pal.ROSE,linewidth=.55,zorder=3)
paired.axhspan(0,.72,color=pal.MINT,alpha=.09,zorder=-2)
paired.axhspan(-.86,0,color=pal.BLUSH,alpha=.12,zorder=-2)
paired.set_ylabel("AMG time − LoopPrec time (s)",fontsize=7.7)
paired.set_ylim(-.86,.72)
paired.set_yticks([-.8,-.6,-.4,-.2,0,.2,.4,.6])
assert delta.min()>-.86 and delta.max()<.72, (delta.min(),delta.max())
fig.savefig(HERE/"figures"/"reuse.pdf")

# Export the same vector axes separately. LaTeX supplies the panel labels.
for heading in fig.texts:
    heading.set_visible(False)
width = fig.get_figwidth() / 2
top = ax.get_position().y1 * fig.get_figheight() + .11
for i, (panel, name) in enumerate(((ax, "total"), (paired, "difference"))):
    for axis in fig.axes:
        axis.set_visible(axis is panel)
    bounds = Bbox.from_extents(i * width, .04, (i + 1) * width, top)
    fig.savefig(HERE/"figures"/f"reuse_{name}.pdf", bbox_inches=bounds,
                metadata={"CreationDate": None})
plt.close(fig)
