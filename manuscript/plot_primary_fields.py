"""Physical orthographic projection, soil cutaways and matched COMSOL comparisons."""
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from matplotlib.collections import PolyCollection
import paper_palette as p
from matched_fields import pair_fields, NAMES, OUT

MM=1/25.4
STYLE={"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,
       "mathtext.fontset":"dejavusans","text.color":p.INK,"axes.labelcolor":p.INK,
       "xtick.color":p.INK,"ytick.color":p.INK, "savefig.facecolor":"white"}
DPI=500

def camera(yaw=23,elevation=26):
    yaw,el=np.deg2rad([yaw,elevation])
    # Positive x along the long dimension, positive y away from the viewer.
    # An orthonormal camera basis gives the same scale per physical metre.
    return np.array([[np.cos(yaw),np.sin(yaw),0.],
                    [-np.sin(yaw)*np.sin(el),np.cos(yaw)*np.sin(el),np.cos(el)]])

def project(mat,x,y,z):
    return np.einsum('ij,j...->i...',mat,np.stack(np.broadcast_arrays(x,y,z)))

def pipe(ax,mat,case,front,back,order=10):
    """Projected cylinder with an opaque circular end. No field inside it."""
    r=case["pipe_radius"]; xc=case["xc"]; zc=case["zc"]
    pos=lambda t,y:project(mat,xc+r*np.cos(t),y,zc+r*np.sin(t))
    # Cross-section tangent angles to the projected cylinder axis.
    normal=np.array([-mat[1,1],mat[0,1]])
    v=normal @ mat[:,[0,2]]
    ax.fill(*pos(np.linspace(0,2*np.pi,128),back),color=p.EDGE,ec=p.EDGE,lw=.2,zorder=order-.1)
    t0=np.arctan2(v[1],v[0]);t=np.linspace(t0,t0+np.pi,99)
    a,b=pos(t,front).T,pos(t,back).T
    quads=np.stack((a[:-1],b[:-1],b[1:],a[1:]),axis=1)
    s=np.linspace(0.,1.,len(quads))
    shade=.25+.55*np.exp(-((s-.27)/.27)**2)+.15*s
    ax.add_collection(PolyCollection(quads,facecolors=[p.mix(p.INK,"white",f) for f in shade],
          antialiaseds=False,edgecolors="none",zorder=order,rasterized=True))
    for j in (0,-1):
        ax.plot(*np.stack([a[j],b[j]]).T,color="white",lw=.55,zorder=order+1)
        ax.plot(*np.stack([a[j],b[j]]).T,color=p.INK,lw=.23,zorder=order+2)
    t=np.linspace(0,2*np.pi,100)
    ax.fill(*pos(t,front),color=p.EDGE,ec="white",lw=.4,zorder=order+3)
    ax.fill(*project(mat,xc+.74*r*np.cos(t),front,zc+.74*r*np.sin(t)),
            color=p.INK,ec=p.GRAY,lw=.28,zorder=order+4)

def cutaway(ax,case,axes,soil,data,cmap,norm,mat=None):
    """Interpolate nodal scalars within each visible face using valid soil nodes."""
    if mat is None: mat=camera()
    xl,yl,h=case["lx"]/2,case["ly"]/2,case["hs"]
    cut=.40*h
    interp=RegularGridInterpolator(axes,np.stack([np.where(soil,data,0.),soil],axis=-1))
    def surface(x,y,z):
        X,Y,Z=np.broadcast_arrays(x,y,z)
        def mid(a):
            return (a[1:,:-1]+a[1:,1:]+a[:-1,1:]+a[:-1,:-1])*.25
        a,b,c=[mid(w) for w in (X,Y,Z)]
        pts=tuple(np.clip(A,grid[0],grid[-1]) for A,grid in zip((c,b,a),axes))
        v,w=interp(pts).transpose(2,0,1)
        vals=np.divide(v,w,where=w>0,out=np.zeros_like(v))
        inside=np.hypot(a-case["xc"],c-case["zc"])<case["pipe_radius"]
        surf=np.ma.masked_where((w<=0)|inside,vals)
        U,V=project(mat,X,Y,Z)
        ax.pcolormesh(U,V,surf,cmap=cmap,norm=norm,shading="flat",
                      rasterized=True,antialiased=False,lw=0)
        for idx in (np.s_[0,:],np.s_[-1,:],np.s_[:,0],np.s_[:,-1]):
            ax.plot(U[idx],V[idx],color=p.INK,lw=.32,alpha=.58,zorder=3)
    x=np.linspace(-xl,xl,325)[None,:]
    for ya,yb,hz in ((0.,yl,h),(-yl,0.,cut)):
        y=np.linspace(ya,yb,61)
        surface(x,y[:,None],hz)
        surface(x,ya,np.linspace(cut if ya==0 else 0,hz,56)[:,None])
        surface(xl,y[None,:],np.linspace(0,hz,68)[:,None])
    pipe(ax,mat,case,-yl,0.)
    dim=mat[0,0]*xl+mat[0,1]*yl
    low=mat[1,0]*xl-mat[1,1]*yl
    high=-low+mat[1,2]*h
    ax.set(xlim=(-dim-.02,dim+.02),ylim=(low-.02,high+.02),aspect="equal")
    ax.axis("off")

def colorbar(fig,rect,cmap,norm,ticks,title,fmt=None,size=9.5):
    bar=fig.add_axes(rect)
    cb=fig.colorbar(cm.ScalarMappable(norm=norm,cmap=cmap),cax=bar,
                    orientation="horizontal",ticks=ticks,format=fmt)
    cb.outline.set_edgecolor(p.EDGE);cb.outline.set_linewidth(.26)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=2.3,pad=2,labelsize=size,width=.6,color=p.EDGE)
    cb.ax.set_title(title,fontsize=size+.7,pad=5,color=p.INK)

def compare(rows,disp):
    # The two data columns use the same linear scale across all cases. The
    # adjacent error field has a separate square-root scale with physical ticks.
    fig=plt.figure(figsize=(180*MM,188*MM))
    if disp:
        field=(p.DISPLACEMENT,colors.Normalize(0,11),[0,2,4,6,8,10,11],
               r"Displacement   $\|\mathbf{u}\|_2$  ($\mu$m)")
        error=(p.DEVIATION,colors.PowerNorm(.5,0,.81),[0,.09,.36,.81],
               r"$\|\Delta\mathbf{u}\|_2$  ($\mu$m)")
    else:
        field=(p.SIGNED,colors.Normalize(-1,1),[-1,-.5,0,.5,1],
               r"Pore pressure   $\mathrm{Re}(p/P_0)$")
        error=(p.DEVIATION,colors.PowerNorm(.5,0,.09),[0,.01,.04,.09],
               r"$|\Delta p|/P_0$")
    left=[.006,.342,.678]; width=.316
    for x,hdr in zip(left,["COMSOL","LoopPrec","Absolute difference"]):
        fig.text(x+width/2,.975,hdr,fontsize=11.1,weight="bold",ha="center",va="center")
    for i,(case,axes,soil,q,u,err) in enumerate(rows):
        top=.935-i*.207
        fig.text(.008,top-.015,"abcd"[i],weight="bold",fontsize=12,va="center")
        fig.text(.047,top-.016,NAMES[i]+(r"     $t/T=2.25$" if i==3 else ""),
                 va="center",fontsize=10.4)
        fig.text(.984,top-.016,r"$E$ = "+f"{err[int(disp)]:.2f}%",va="center",
                 ha="right",fontsize=10,color=p.mix(p.CLAY,p.INK,.33))
        for j,v in enumerate(u if disp else q):
            cmap,norm=(field if j<2 else error)[:2]
            assert v[soil].min()>=norm.vmin-1e-10 and v[soil].max()<=norm.vmax+1e-10
            ax=fig.add_axes([left[j],top-.179,width,.147])
            cutaway(ax,case,axes,soil,v,cmap,norm)
    colorbar(fig,[.046,.048,.565,.016],*field,fmt="%g")
    colorbar(fig,[.712,.048,.250,.016],*error,fmt="%g")
    name="primary_"+("displacement" if disp else "pressure")+"_3d.pdf"
    fig.savefig(OUT/name,dpi=DPI)
    plt.close(fig)

if __name__=="__main__":
    with plt.rc_context(STYLE):
        rows=list(pair_fields())
        for disp in (True,False):
            compare(rows,disp)
