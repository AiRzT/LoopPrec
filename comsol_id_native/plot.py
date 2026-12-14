"""Plot independent COMSOL reference checks on identical points."""
from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator
H=Path(__file__).resolve().parent
ref=json.loads((H/"comparison.json").read_text())
h8=json.loads((H/"h8_secondary.json").read_text())
d=np.load(H/"comparison.npz")
c=next(v for v in json.loads((H/"cases_manifest.json").read_text())["cases"] if v["case_id"]==ref["case"])
teal="#057567"
blue="#3157a6"
amber="#ce522a"
ink="#182f41"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
 "axes.labelcolor":ink,"text.color":ink,"axes.edgecolor":"#627581","axes.linewidth":.7,
 "xtick.color":ink,"ytick.color":ink,"xtick.labelsize":8.5,"ytick.labelsize":8.5,
 "xtick.major.size":3,"ytick.major.size":3,"axes.spines.top":False,"axes.spines.right":False})
fig=plt.figure(figsize=(10.7,4.25),facecolor="white")
def head(x,lab,title):
    fig.text(x,.922,lab,fontsize=14,weight="bold")
    fig.text(x+.027,.922,title,fontsize=11,weight="bold")
head(.014,"a","Pressure amplitude at the pipe midplane")
head(.506,"b","Differences relative to quadratic COMSOL")
ax=fig.add_axes([.078,.21,.377,.55])
ax.grid(axis="y",color="#dbe3e9",lw=.7)
for name,lab,col,ls in [("p2f","COMSOL P2/P2",teal,"-"),("n2","COMSOL P1/P2",blue,":"),("lbr","Looped + LBR",amber,"--")]:
    a=np.arange(513)*360/512
    v=abs(d[name][3,6624:].reshape(65,512)[32])*c["p0_pa"]
    ax.plot(a,np.r_[v,v[0]],label=lab,color=col,ls=ls,lw=2.1 if name=="p2f" else 1.55)
ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel="Circumferential angle (degrees)",ylabel="Pore pressure (Pa)")
ax.legend(ncols=3,loc="lower center",bbox_to_anchor=(.485,1.02),frameon=False,fontsize=8,columnspacing=1.15,handlelength=1.9)
ax=fig.add_axes([.644,.21,.315,.55])
names=("displacement","pressure","wall_pressure","pressure_force_xz")
pts=[[ref["comsol_cross_order_pct"]["n2_vs_p2f"][k] for k in names],
     [h8["p2f"]["h8_vs_comsol_pct"][k] for k in ("soil_u","soil_p","ring_p","joint_force")],
     [ref["lbr_vs_comsol_pct"]["p2f"][k] for k in names]]
ax.set_xscale("log")
for j,(name,col,mark) in enumerate([("COMSOL P1/P2",blue,"o"),("Custom H8",teal,"s"),("Looped + LBR",amber,"D")]):
    ax.scatter(pts[j],np.arange(4)+.22*(j-1),s=38,color=col,marker=mark,lw=.6,edgecolor="white",label=name,zorder=4)
ax.set_yticks(range(4),["Displacement","Pore pressure","Ring pressure","Pressure force"])
ax.tick_params(axis="y",length=0,pad=6)
ax.set_ylim(3.5,-.5)
ax.spines["left"].set_visible(False)
ax.set_xticks([.001,.01,.1,1,5],["0.001","0.01","0.1","1","5"])
ax.set_xlim(min(np.min(pts)*.55,.005),9)
ax.xaxis.set_minor_locator(NullLocator())
ax.grid(axis="x",color="#c6d0d6",lw=.65)
ax.grid(axis="y",color="#e2e8ec",lw=.65)
ax.set_xlabel("Relative complex-field difference (%)")
ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.374,1.02),frameon=False,fontsize=8,columnspacing=1,handlelength=1.1,handletextpad=.4)
fig.text(.016,.033,"P1/P2 and P2/P2 indicate displacement / pressure order. Panel b uses 6,048 soil sites and 576 ring sites, with complex x and z forces.",fontsize=8,color="#4f6473")
for ext in (".pdf",".png"):fig.savefig(H/("native_comparison"+ext),dpi=300)
plt.close(fig)
