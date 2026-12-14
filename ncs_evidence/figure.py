"""Generate editable vector and raster evidence panels from the audited records."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
D=Path(__file__).resolve().parent
summary=pd.read_csv(D/'scale/summary.csv')
pre='--initial' in sys.argv
mpl.rcParams.update({'font.size':9.4,'font.family':'DejaVu Sans','pdf.fonttype':42,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#9ba9b6',
    'axes.labelcolor':'#263648','text.color':'#142938','xtick.color':'#30445a','ytick.color':'#30445a',
    'axes.titleweight':'bold','axes.titlepad':14,'axes.titlesize':11.6,
    'ytick.major.size':0,'xtick.major.size':3,'axes.axisbelow':True})
fig,aa=plt.subplots(2,2,figsize=(11.2,8.1))
fig.subplots_adjust(left=.102,right=.937,top=.907,bottom=.114,wspace=.46,hspace=.59)
teal='#007968';navy='#294c78';orange='#c96229';grey='#677789'
def title(a,i,name,sub):
    a.text(-.155,1.14,i,fontsize=16,weight='bold',transform=a.transAxes)
    a.text(0,1.15,name,fontsize=12,weight='bold',transform=a.transAxes)
    a.text(0,1.052,sub,fontsize=9.3,transform=a.transAxes,color='#495d6c')
a=aa[0,0]
title(a,'a','Biot field errors after 16 iterations','24 material fields  /  50 fine-grid operator products per solve')
q=pd.read_csv(D/'mechanism/budget.csv')
q=q.pivot(index='case',columns='method',values=['u_err_pct','q_err_pct'])
a.set_yscale('log');a.set_ylim(.18,60);a.set_xlim(-1.42,5.13)
for ix,var in enumerate(['u_err_pct','q_err_pct']):
    x=ix*3+np.array([0,1])
    for case,vals in q[var].iterrows():
        a.plot(x,vals[['jac_damped','full']],lw=.8,c='#c3cdd1',zorder=1)
    for j,(key,col) in enumerate([('jac_damped',grey),('full',teal)]):
        v=q[var][key]
        a.scatter(np.full(len(v),x[j]),v,s=15,alpha=.4,c=col,edgecolor='none')
        a.scatter(x[j],v.median(),c=col,marker='D',s=43,edgecolor='white',zorder=4)
        a.annotate(f'{v.median():.2f}%',(x[j],v.median()),xytext=((-14 if j==0 else 13),0),textcoords='offset points',
                   va='center',ha='right' if j==0 else 'left',color=col,weight='bold',fontsize=9)
a.set_xticks([0,1,3,4],['JJJ','JNJ','JJJ','JNJ'])
for i,name in enumerate(['Displacement','Pore pressure']):a.text(i*3+.5,-.19,name,ha='center',transform=a.get_xaxis_transform())
a.set_yticks([.2,.5,1,2,5,10,20,50],['0.2','0.5','1','2','5','10','20','50'])
a.set_ylabel('Relative field error (%)');a.grid(axis='y',color='#e6ebef')
a=aa[0,1]
title(a,'b','Transfer with frozen Biot weights','FGMRES runs reaching $10^{-8}$ within 256 iterations')
t=pd.read_csv(D/'transfer/by_case.csv')
tags=['fg_jac','fg_net','fg_jac3','fg_hybrid','fg_amg','fg_ilu']
y=t.groupby(['method','kind']).strict.sum().unstack().loc[tags,['elasticity','darcy','thermoelasticity']].to_numpy()
a.imshow(y,cmap=LinearSegmentedColormap.from_list('mt',['#f6f8f9','#9dcdc6','#00665b']),vmin=0,vmax=12,aspect='auto')
for i,row in enumerate(y):
    for j,v in enumerate(row):
        a.text(j,i,str(v)+' / 12',ha='center',va='center',color='white' if v>=10 else '#182e41',weight='bold' if i==3 else 'normal')
a.set_yticks(range(6),['J','N','JJJ','JNJ','AMG','ILU']);a.get_yticklabels()[3].set_weight('bold')
a.set_xticks([0,1,2],['Elasticity','Darcy','Thermoelasticity'])
for k in range(5):a.axhline(k+.5,color='white',lw=1.6)
for k in range(2):a.axvline(k+.5,color='white',lw=1.6)
for u in a.spines.values():u.set_visible(False)
a=aa[1,0]
title(a,'c','Cost of neural correction at each level','Biot  /  four matched cases per grid  /  residual target $10^{-8}$')
u=summary.query('experiment=="runs" and tau==1e-8').pivot(index='scale',columns='tag',values='solve_s')
a.set_yscale('log')
for tag,label,col,ms,ls in [('loop','Looped, all levels',orange,'s','-'),('don','HINTS-style DON',navy,'^','--'),
                          ('jac','Two Jacobi steps',grey,'o',':'),('bottom','Looped, base only',teal,'D','-')]:
    a.plot([.289,.990,2.365],u[tag],ls,marker=ms,color=col,linewidth=2,ms=5,label=label)
a.set_xticks([.289,.990,2.365],['0.289','0.990','2.365']);a.set_xlim(.13,2.51)
a.set_ylim(.2,32)
a.set_yticks([.25,.5,1,2,4,8,16],['0.25','0.5','1','2','4','8','16'])
a.grid(axis='y',color='#e6ebef');a.legend(frameon=False,ncol=2,fontsize=8.5,loc='upper left',columnspacing=1.1,handlelength=2)
a.set_xlabel('Free complex unknowns (millions)');a.set_ylabel('Median solve time (s)')
a=aa[1,1]
pool=[pd.read_csv(D/'scale'/f/'all.csv') for f in ['runs','placement']] if pre else [pd.read_csv(D/'scale/pooled.csv').query('experiment==@v') for v in ['pooled','pooled_base']]
title(a,'d','Base-only Looped against each alternative',f'2.36 million unknowns  /  {4 if pre else 8} paired cases  /  residual target $10^{{-8}}$')
data=[('don','DON, all levels',0),('bottom_don','DON, base only',1),('same','SkipDON, all levels',0),('gmg','Fixed-stress GMG',0),('amg','Fixed-stress AMG',0),('jac','Two Jacobi steps',0),('bottom_j12','12 Jacobi at base',1)]
if not pre:
    pool.append(pd.read_csv(D/'scale/cost/all.csv'))
    data.append(('bottom_j36','36 Jacobi at base',2))
a.axvline(1,color='#546675',ls='--',lw=1.1)
lows=[];highs=[]
for i,(tag,name,block) in enumerate(data):
    x=pool[block].query('scale==4 and tau==1.e-8 and tag in ["bottom",@tag]')
    assert x.passed.all()
    w=x.pivot(index='case',columns='tag',values='solve_s')
    v=w[tag]/w.bottom
    m=v.median()
    a.hlines(i,v.min(),v.max(),lw=1.3,color='#b2c3cc')
    a.scatter(v,np.full(len(v),i),s=25,c='#91a6b1',edgecolor='white',lw=.5,zorder=2)
    a.scatter(m,i,c=teal if m>1 else orange,s=40,marker='D',edgecolor='white',lw=.5,zorder=3)
    lows.append(v.min());highs.append(v.max())
    a.text(1.008,i,f'{m:.2f}×',ha='left',va='center',color=teal if m>1 else orange,weight='bold',transform=a.get_yaxis_transform())
a.set_xlim(min(.78,min(lows)-.05),max(highs)+.06);a.set_yticks(range(len(data)),[v[1] for v in data]);a.invert_yaxis()
a.set_xlabel('Alternative solve time / base-only Looped solve time')
a.grid(axis='x',color='#e6ebef')
fig.text(.06,.018,'J, Jacobi step     N, frozen neural correction     DON, Biot-adapted DeepONet     Diamonds, medians     GPU timings exclude setup and independent checks.',fontsize=8.5,color='#4b5c68')
for ext in ('png','pdf'):
    fig.savefig(D/('evidence.'+ext),dpi=220,facecolor='white')
