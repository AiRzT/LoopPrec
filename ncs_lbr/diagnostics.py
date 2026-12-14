"""Plot full-residual histories separately from changes caused by grid refinement."""
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,LogFormatterMathtext,NullLocator
from summarize import D

def main():
    with (D/'grid_changes.csv').open() as f:
        grid=list(csv.DictReader(f))
    def load(stage):
        row=json.loads(next((D/stage).glob('g14_case*.json')).read_text())
        # Retain the accepted state at each boundary when the hook ran.
        h={s:(u,q) for s,u,q in row['history']}
        return np.column_stack([list(h),np.array(list(h.values()))])
    a,b,z=load('g14'),load('polished'),load('b14')
    b[:,0]+=a[-1,0]
    history=np.vstack((a,b[1:]))
    navy='#17344c'
    teal='#017566'
    rust='#b34119'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                        'text.color':navy,'axes.labelcolor':navy,'axes.edgecolor':'#839196',
                        'xtick.color':navy,'ytick.color':navy,'axes.spines.right':False,
                        'axes.spines.top':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.2,4.05),width_ratios=[1.45,1])
    fig.subplots_adjust(left=.085,right=.977,top=.825,bottom=.18,wspace=.36)
    for p,label in [(ax,'a    Equation residuals at 103 million unknowns'),(bx,'b    Field changes across grids')]:
        p.set_title(label,loc='left',fontsize=11,pad=23,fontweight='bold')
        p.grid(axis='y',color='#dbe3e6',lw=.6)
        p.set_axisbelow(True)
        p.tick_params(length=3)
    ax.set_yscale('log')
    ax.set_ylim(1e-15,1)
    ax.set_xlim(0,5650)
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=7))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axvspan(a[-1,0],5650,color='#eaf4f6')
    ax.axvline(a[-1,0],lw=.8,color='#7396a2')
    ax.plot(history[:,0],history[:,1],color=teal,lw=1.8,label='LBR, displacement')
    ax.plot(history[:,0],history[:,2],color=rust,lw=1.15,label='LBR, pore pressure')
    ax.plot(z[:,0],z[:,1],color=navy,ls='--',lw=1.1,label='Fixed, displacement')
    ax.plot(z[:,0],z[:,2],color='#735581',ls=':',lw=1.1,label='Fixed, pore pressure')
    ax.text(.015,1.02,r'Both methods to $10^{-8}$',transform=ax.transAxes,va='bottom',fontsize=8.5)
    ax.text(.985,1.02,r'LBR to $10^{-10}$',transform=ax.transAxes,ha='right',va='bottom',fontsize=8.5)
    ax.set_ylabel('Relative residual')
    ax.set_xlabel('FGMRES iteration')
    ax.legend(loc='lower left',fontsize=7.6,frameon=False)
    bx.text(0,1.02,'Relative to the 14× solution',transform=bx.transAxes,va='bottom',fontsize=8.5)
    rows=[r for r in grid if r['fine']=='14' and r['case']=='ID']
    pos=np.arange(3)
    for region,dx,hatch in [('soil',-.2,''),('within_5cm',.2,'///')]:
        for block,offset,col in [('u',-.089,teal),('q',.089,rust)]:
            y=[100*float(next(r for r in rows if r['region']==region and int(r['coarse'])==i)['rel_'+block]) for i in (4,5,7)]
            bx.bar(pos+dx+offset,y,.171,color=col,edgecolor='white',linewidth=.2,hatch=hatch,
                   label=('Displacement' if block=='u' else 'Pore pressure')+(', all soil' if not hatch else ', near pipe'))
    bx.set_xticks(pos,['4×','5×','7×'])
    bx.set_ylim(0,2.95)
    bx.set_xlabel('Coarser grid')
    bx.set_ylabel('Relative field difference (%)')
    bx.legend(loc='upper right',ncol=1,fontsize=7.4,frameon=False,labelspacing=.25)
    for fmt in ('png','pdf'):
        fig.savefig(D/('diagnostics.'+fmt),dpi=220,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    main()

