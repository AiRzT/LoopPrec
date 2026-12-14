"""Publication figure based on the actual H8 mesh, phasors and comparisons."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.tri import Triangulation
from matplotlib.ticker import NullLocator
from compare_fields import make,load_case,read,lbr_source,sample

path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"verified"
out=read(path/"comparison.json")
q=read(path/"convergence.json")["quadrature"][-1]
c=load_case()
m=make(5)
m["values"]=np.load(path/"L5.npy",mmap_mode="r")
mp=lbr_source(c)
p=m["p"]
centre=np.array([c["xc"],c["zc"]])
xy=(p-centre)*1000.
quads=m["quad"]
window=np.all(np.abs(xy[quads].mean(axis=1))<[123.,109.],axis=1)
quads=quads[window]
indices,local=np.unique(quads.ravel(),return_inverse=True)
local=local.ravel().reshape(-1,4)
tri=Triangulation(*xy[indices].T,triangles=np.vstack((local[:,[0,1,2]],local[:,[0,2,3]])))
points=np.column_stack((p[indices,0],np.zeros(len(indices)),p[indices,1]))
fl=m["values"][3,indices,len(m["y"])//2]
ml=sample(mp,points)[0][3]
ink="#182f41"
teal="#057d79"
orange="#c54e20"
blue="#37619b"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
 "axes.labelcolor":ink,"text.color":ink,"axes.edgecolor":"#627581","axes.linewidth":.7,
 "xtick.color":ink,"ytick.color":ink,"xtick.labelsize":8.5,"ytick.labelsize":8.5,
 "xtick.major.size":3,"ytick.major.size":3,"axes.spines.top":False,"axes.spines.right":False})
fig=plt.figure(figsize=(10.6,7.65),facecolor="white")
def title(x,y,t,s):
    fig.text(x,y,t,fontsize=14,weight="bold",va="baseline")
    fig.text(x+.031,y,s,fontsize=11,weight="bold",va="baseline")
title(.028,.946,"a","Body-fitted mesh near the pipe")
title(.507,.946,"b","Pore-pressure difference at the midplane")
for a,left in enumerate([.083,.566]):
    ax=fig.add_axes([left,.575,.319,.325])
    ax.set_aspect("equal",adjustable="box")
    ax.set_xlim(-116,116)
    ax.set_ylim(-92,104)
    ax.set_xticks([-100,-50,0,50,100])
    ax.set_yticks([-75,-50,-25,0,25,50,75,100])
    ax.set_xlabel("Horizontal offset (mm)")
    ax.set_ylabel("Vertical offset (mm)")
    ax.text(0,0,"Pipe",ha="center",va="center",fontsize=10,color=ink)
    if not a:
        ax.add_collection(LineCollection(xy[quads[:,[0,1,2,3,0]]],colors="#355268",linewidths=.23,rasterized=True))
        ax.plot(*xy[np.r_[m["wall_order"],m["wall_order"][0]]].T,color=ink,lw=1)
    else:
        values=100*abs(ml-fl)
        img=ax.tripcolor(tri,values,shading="gouraud",cmap="magma",vmin=0,vmax=np.ceil(max(values)),rasterized=True)
        cb=fig.colorbar(img,cax=fig.add_axes([.905,.596,.012,.28]))
        cb.set_label(r"$100\,|p_\mathrm{LBR}-p_\mathrm{FEM}|/P_0$ (%)",fontsize=9)
title(.028,.432,"c","Grid refinement and method comparison")
title(.566,.432,"d","Pressure around the pipe at y = 0")
ax=fig.add_axes([.156,.126,.351,.233])
ax.set_xscale("log")
labels=["Domain u","Domain p","Near-pipe u","Near-pipe p","Ring p","Pressure force"]
rows=[("fem3_vs_fem4","Coarse to medium","o",blue),("fem4_vs_fem5","Medium to fine","s",teal),
      ("lbr_vs_fem5","LBR vs fine FEM","D",orange)]
for k,(key,lab,marker,col) in enumerate(rows):
    val=out["lumped_nodal_percent"][key]
    vec=[val[r][d] for r in ("soil","within_5cm") for d in ("displacement","pressure")]
    vec+=[q[key.replace("_vs_","_to_")+s] for s in ("_p_pct","_force_pct")]
    ax.scatter(vec, np.arange(6)+(k-1)*.19,s=29,marker=marker,facecolors=col,
               edgecolors="white",lw=.5,label=lab,zorder=4)
ax.set_yticks(range(6),labels)
ax.tick_params(axis="y",length=0,pad=7)
ax.spines["left"].set_visible(False)
ax.set_ylim(5.55,-.53)
ax.set_xlim(.004,9)
ax.set_xticks([.01,.1,1,5],["0.01","0.1","1","5"])
ax.xaxis.set_minor_locator(NullLocator())
ax.grid(axis="x",color="#c6d0d6",lw=.65)
ax.grid(axis="y",color="#e2e8ec",lw=.6)
ax.set_xlabel("Relative complex-field difference (%)")
ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.38,1.035),ncol=3,handlelength=1,
          columnspacing=1.3,fontsize=8,handletextpad=.45,borderaxespad=0)
ax=fig.add_axes([.631,.126,.33,.233])
a=np.linspace(0,360,1025)
t=np.deg2rad(a)
r=c["pipe_radius"]+.0001
pts=np.column_stack((c["xc"]-r*np.cos(t),np.zeros(len(t)),c["zc"]+r*np.sin(t)))
for src,ls,col,lab in ((m,"-",teal,"Fine FEM"),(mp,"--",orange,"Looped + LBR")):
    v=sample(src,pts)[0][3]
    ax.plot(a,abs(v)*c["p0_pa"],ls=ls,lw=1.7,color=col,label=lab)
ax.set_xticks(np.arange(0,361,90))
ax.set_xlim(0,360)
ax.set_xlabel("Circumferential angle (degrees)")
ax.set_ylabel("Pressure amplitude (Pa)")
ax.grid(axis="y",lw=.6,color="#d4dfe5")
ax.legend(loc="lower center",bbox_to_anchor=(.5,1.035),ncol=2,frameon=False,fontsize=8.5,borderaxespad=0)
fig.text(.028,.025,"Near-pipe region within 50 mm of the wall. Ring and force evaluated at a 0.1 mm offset using 1,024 angles and 129 sections.",fontsize=8,color="#4f6473")
for ext in ("pdf","png"):
    fig.savefig(path/("grid_convergence."+ext),dpi=320)
plt.close(fig)
