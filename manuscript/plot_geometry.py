"""Analytic view of the 840-contrast trench and archived three-dimensional inputs."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Polygon
from matplotlib.collections import PolyCollection
from plot_primary_fields import camera, project, cutaway, pipe, colorbar, MM, DPI, STYLE
from matched_fields import OUT, CASES, FEM, RESULTS, grid
import paper_palette as p

def conductivity(case):
    lines=(FEM/case["log10k_grid_file"]).read_text().splitlines()
    first=lines.index("% Grid")+1
    x,y,z=[np.fromstring(line,sep=" ") for line in lines[first:first+3]]
    field=np.fromstring(" ".join(lines[lines.index("% Data")+1:]),sep=" ")
    return (z,y,x),field.reshape(len(z),len(y),len(x))

def geometry(ax,c):
    mat=camera(26,22)
    P=lambda x,y,z:project(mat,x,y,z)
    front,back=-c["ly"]/2,c["ly"]/2
    a,b=-c["lx"]/2,c["lx"]/2
    h=c["hs"]; xc=c["xc"]; r=c["pipe_radius"]
    edge=p.mix(p.CLAY,p.INK,.35)
    # Exact hard-OOD generator envelope, before the 22 mm tanh transition.
    bottom=max(.08,c["zc"]-1.2*r)
    base=1.9*r; top=base+.9*(h-bottom)
    def face(vertices,ink,z,outline=edge,lw=.67,alpha=1.):
        poly=Polygon(np.array([P(*v) for v in vertices]),closed=True,facecolor=ink,
                     edgecolor=outline,lw=lw,joinstyle="round",zorder=z,alpha=alpha)
        ax.add_patch(poly)
        return poly
    def line(x,y,z,col,order=6,**kw):
        ax.plot(*P(x,y,z),c=col,zorder=order,**kw)
    def leader(label,pt,xy,align="left",clr=p.INK,size=10.5):
        pt=np.array(pt)
        sign=1 if align=="left" else -1
        ax.plot([pt[0],xy[0]-.12*sign,xy[0]-.035*sign],[pt[1],xy[1],xy[1]],
                color=clr,lw=.7,zorder=31)
        ax.plot(*pt,"o",mec="white",mew=.45,ms=3.4,c=clr,zorder=32)
        ax.text(*xy,label,ha=align,va="center",fontsize=size,color=clr,zorder=33)
    def dim(A,B,d,m):
        A,B,d=map(np.asarray,[A,B,d]); s=A+d; e=B+d
        for pt in (A,B):
            ax.plot(*np.array([pt+.14*d,pt+1.21*d]).T,lw=.54,color=p.EDGE,zorder=25)
        ax.annotate("",xy=s,xytext=e,arrowprops=dict(arrowstyle="<->",lw=.68,
                    color=p.INK,shrinkA=0,shrinkB=0,mutation_scale=8.8),zorder=26)
        ax.text(*((s+e)/2),m,ha="center",va="center",fontsize=10.2,
                bbox=dict(fc="white",ec="none",pad=1.7),
                rotation=np.rad2deg(np.arctan2(*(e-s)[::-1])),zorder=27)
    face([(b,front,0),(b,back,0),(b,back,h),(b,front,h)],p.mix(p.SAND,p.ROSE,.27),1)
    face([(a,front,0),(b,front,0),(b,front,h),(a,front,h)],p.mix(p.SAND,"white",.48),2)
    face([(a,front,h),(b,front,h),(b,back,h),(a,back,h)],p.mix(p.SAND,"white",.72),3)
    # Sparse stippling distinguishes soil from the water layer. It is not a mesh.
    rng=np.random.default_rng(9404)
    ax.scatter(*P(rng.uniform(a+.005,b-.005,1550),front,rng.uniform(.005,h-.005,1550)),
               s=.64,c=p.CLAY,lw=0,alpha=.32,zorder=3)
    face([(xc-top,front,h),(xc+top,front,h),(xc+base,front,bottom),(xc-base,front,bottom)],
         p.mix(p.GOLD,p.SAND,.2),4)
    face([(xc-top,front,h),(xc+top,front,h),(xc+top,back,h),(xc-top,back,h)],
         p.mix(p.SAND,p.GOLD,.39),4)
    pipe(ax,mat,c,front,back,order=5)
    # Plane free-surface displacement at phase zero. The water is not meshed.
    d=c["water_depth_m"]
    wave=lambda x,y: h+d+.5*c["wave_height_m"]*np.cos(c["kx"]*x+c["ky"]*y)
    xx,yy=np.meshgrid(np.linspace(a,b,221),np.linspace(front,back,49))
    zz=wave(xx,yy)
    xn=xx[0];yn=yy[:,0]
    for x,y in ((xn,np.full_like(xn,front)),(np.full_like(yn,b),yn)):
        upper=P(x,y,wave(x,y)).T
        lower=P(x[::-1],y[::-1],h).T
        ax.fill(*np.vstack([upper,lower]).T,fc=p.MINT,alpha=.13,ec="none",zorder=11)
    for x,y in ((a,front),(b,front),(b,back),(a,back)):
        line(x,y,[h,wave(x,y)],p.TEAL,lw=.58,alpha=.62,order=12)
    # Pressure and positive downward traction amplitude on the mudline.
    for x in (-.78,-.53,.25,.50,.75):
        y=-.485
        amp=np.cos(c["kx"]*x+c["ky"]*y)
        if amp>.05:
            ax.annotate("",xy=P(x,y,h+.008),xytext=P(x,y,h+.064+.19*amp),
                        arrowprops=dict(arrowstyle="-|>",color=p.CLAY,mutation_scale=9.2,
                                        lw=1.1,shrinkA=0,shrinkB=0),zorder=14)
    sea=p.scale("wave", [p.mix(p.TEAL,p.MINT,.65),p.mix(p.MINT,"white",.58),p.mix(p.MINT,p.TEAL,.35)])
    ax.pcolormesh(*P(xx,yy,zz),np.sin(c["kx"]*xx+c["ky"]*yy),cmap=sea,
                  shading="gouraud",rasterized=True,zorder=15)
    for y in np.linspace(front,back,9):
        line(xn,y,wave(xn,y),"white",lw=.52,alpha=.76,order=16)
    for x in np.linspace(a,b,29):
        line(x,yn,wave(x,yn),"white",lw=.35,alpha=.76,order=16)
    for x,y in ((a,yn),(b,yn),(xn,front),(xn,back)):
        line(x,y,wave(x,y),p.TEAL,lw=1.05 if np.isscalar(y) and y==front else .69,order=17)
    # Vector parallel to (kx,ky,0) in horizontal space.
    origin=np.array([.37,1.36])
    end=origin+mat@np.array([c["kx"],c["ky"],0])*.65
    ax.annotate("",xy=end,xytext=origin,arrowprops=dict(arrowstyle="-|>",mutation_scale=14,
                color=p.DEEP,lw=2,shrinkA=0,shrinkB=0),zorder=31)
    ax.text(.38,1.445,r"Wave direction   $\beta=9.05^\circ$",fontsize=11.3,
            weight="bold",color=p.DEEP,ha="left")
    ax.text(-1.43,.33,"Seabed",color=edge,fontsize=10.6,weight="bold",zorder=22)
    leader("Backfill",P(xc-top*.68,.035,h),(.885,1.13),clr=p.INK)
    leader("Rigid pipe,  Ø 0.10 m",P(xc-.85*r,front,c["zc"]),(-.55,.069),align="right")
    ax.text(-1.275,.66,"Mudline load",fontsize=9.7,color=edge,zorder=22)
    ax.plot([-.69,-.635,-.60],[.68,.68,.60],color=edge,lw=.7,zorder=25)
    ax.text(*P(.67,front,.145),"Fixed base",fontsize=9.5,color=edge,rotation=-10.3,
            va="center",ha="center",zorder=22)
    ax.text(*P(b,0,.28),"Roller",fontsize=9.3,color=p.INK,rotation=37.6,
            va="center",ha="center",zorder=22)
    dim(P(a,front,0),P(b,front,0),[-.021,-.126],"3.20 m")
    dim(P(b,front,0),P(b,back,0),[.110,-.12],"1.20 m")
    dim(P(a,front,0),P(a,front,h),[-.15,0],"0.58 m")
    O=np.array([-1.785,1.248])
    for i,mark in enumerate("xyz"):
        dr=mat[:,i]*(.27 if i!=1 else .37)
        ax.annotate("",xy=O+dr,xytext=O,arrowprops=dict(arrowstyle="-|>",mutation_scale=9,
                    color=p.INK,shrinkA=0,shrinkB=0,lw=.95))
        ax.text(*(O+dr*1.30),"$"+mark+"$",ha="center",va="center",size=10.2)
    ax.set(xlim=(-2,1.95),ylim=(-.66,1.65),aspect="equal")
    ax.axis("off")

def main():
    fig=plt.figure(figsize=(180*MM,169*MM))
    case=CASES[2]
    def title(x,y,letter,words):
        fig.text(x,y,letter,fontsize=13,weight="bold",va="center")
        fig.text(x+.041,y,words,fontsize=11.4,weight="bold",va="center")
    title(.006,.97,"a","Wave loading and pipe geometry")
    geometry(fig.add_axes([0,.377,1,.58]),case)
    title(.007,.33,"b","Hydraulic conductivity")
    title(.522,.33,"c","In-phase pore pressure")
    coords,logk=conductivity(case)
    ref=np.load(RESULTS/"realistic_mpm_3d_refs.npz")
    axes=grid(ref)
    z,y,x=np.meshgrid(*axes,indexing="ij")
    soil=np.hypot(x-case["xc"],z-case["zc"])>=case["pipe_radius"]
    left=(p.DISPLACEMENT,colors.Normalize(-5.5,-2.5),[-5.5,-4.5,-3.5,-2.5],
          r"$\log_{10}[k\,/\,(\mathrm{m}\,\mathrm{s}^{-1})]$")
    right=(p.SIGNED,colors.Normalize(-1,1),[-1,-.5,0,.5,1],r"$\mathrm{Re}(p/P_0)$")
    for i,(xyz,mask,field,key) in enumerate(((coords,np.ones_like(logk,bool),logk,left),
                    (axes,soil,ref["ood_q"].real,right))):
        ax=fig.add_axes([.004+.515*i,.094,.476,.213])
        cutaway(ax,case,xyz,mask,field,*key[:2])
        colorbar(fig,[.061+i*.515,.046,.364,.015],*key,fmt="%g",size=9.2)
    fig.savefig(OUT/"trench_setting_3d.pdf",dpi=DPI)
    plt.close(fig)

if __name__=="__main__":
    with plt.rc_context(STYLE):main()
