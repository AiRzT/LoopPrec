"""Quantities measured in the matched runs only. No extrapolated timings."""
from pathlib import Path
import sys
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

D = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results'
with (D/'summary.csv').open() as f:
    rows = {(r['case'],int(r['scale']),r['solver']):r for r in csv.DictReader(f)
            if r['storage']!='direct'}
navy = '#152F45'
teal = '#007B74'
rust = '#BC4B1D'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
    'text.color':navy,'axes.labelcolor':navy,'axes.edgecolor':'#95a7ad',
    'xtick.color':navy,'ytick.color':navy,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False})
fig, axes = plt.subplots(1,3,figsize=(10.3,4.45))
fig.subplots_adjust(left=.168,right=.982,top=.804,bottom=.16,wspace=.18)
pos=np.array([6.25,5.25,4.25,2.75,1.75,.75])
pairs = [(c,s) for c in ['ID','OOD'] for s in (4,5,7)]
for ax,key,title in zip(axes,['solve_peak_GiB','setup_s','solve_s'],
        ['a    Peak GPU memory (GiB)','b    Setup time (s)','c    Solve time (s)']):
    ax.set_title(title,loc='left',color=navy,fontsize=10.5,pad=10,fontweight='bold')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dae3e6',lw=.6)
    ax.axhline(3.5,color='#bacacf',lw=.75)
    ax.set_ylim(.15,6.85)
    ax.set_yticks([])
    ax.tick_params(length=3,labelsize=8)
    bound=0
    for solver,offset,color in [('lbr',.18,teal),('amg',-.18,rust)]:
        data = [rows[c,s,solver] for c,s in pairs]
        y=pos+offset
        v=np.array([float(r[key]) for r in data])
        hi=v.copy()
        ax.barh(y,v,height=.27,color=color)
        if key=='solve_s':
            lo,hi=[np.array([float(r['solve_'+k+'_s']) for r in data]) for k in ('min','max')]
            ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='none',color=navy,lw=.8,capsize=2,capthick=.8)
        bound=max(bound,max(hi))
        for a,b,t in zip(hi,y,v):
            ax.annotate(f'{t:.2f}', (a,b), xytext=(4,0), textcoords='offset points',
                        color=navy,va='center',fontsize=8.1)
    ax.set_xlim(0,bound*1.32)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
for y,(c,s) in zip(pos,pairs):
    text=f"{int(rows[c,s,'amg']['dof'])/1e6:.2f} M"
    axes[0].text(-.055,y,text,ha='right',va='center',transform=axes[0].get_yaxis_transform())
for y,text in [(5.25,'Standard'),(1.75,'High\ncontrast')]:
    axes[0].text(-.625,y,text,ha='left',va='center',transform=axes[0].get_yaxis_transform(),
                 fontweight='bold')
fig.legend(handles=[Patch(color=teal,label='Looped + LBR'),Patch(color=rust,label='Schur–AMG')],
           loc='upper right',bbox_to_anchor=(.994,.996),frameon=False,ncol=2,fontsize=9)
fig.text(.019,.944,'Harmonic Biot  /  Matched single-GPU tests',fontsize=12,fontweight='bold')
fig.text(.019,.039,'M = million free complex unknowns.  Peak allocated during the solve.  One setup per case.  Solve bars show medians and ranges over three runs.',
         fontsize=8,color='#405c6b')
fig.savefig(D/'comparison.pdf',bbox_inches='tight',pad_inches=.09)
fig.savefig(D/'comparison.png',dpi=150,bbox_inches='tight',pad_inches=.09)

