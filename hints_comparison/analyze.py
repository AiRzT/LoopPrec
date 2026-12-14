"""Reduce paired runs by test field. One median per field, not per repetition."""
from pathlib import Path
import numpy as np,pandas as pd,json
D=Path(__file__).resolve().parent
TAU=.003
def load(folder,s):
    raw=pd.concat(pd.read_csv(D/folder/f's{s}_{i}.csv') for i in range(2026121200,2026121224))
    assert not raw.duplicated(['case','rep','tag']).any()
    assert (raw[['fp64_q','fp64_u']].max(axis=1)<=TAU).eq(raw.checked).all()
    assert raw.passed.eq(raw.checked).all(),raw[raw.passed!=raw.checked]
    assert raw.groupby(['tag','case']).size().eq(3 if s==1 else 1).all()
    assert raw.groupby(['tag']).case.nunique().eq(24).all()
    assert (raw.fine_mv>=raw.k+2).all()
    if folder!='fg':assert raw.checked.all()
    raw['block']=raw[['fp64_q','fp64_u']].max(axis=1)
    med=raw.groupby(['case','tag']).median(numeric_only=True).reset_index()
    med['group']=np.where(med.case<2026121212,'ID','hard')
    med['folder']=folder
    return raw,med

def summarize(folders):
    totals=[];paired=[];all_data=[]
    for folder in folders:
        for s in (1,2):
            raw,d=load(folder,s)
            all_data.append(d)
            fastest='hybrid_loop' if s==1 else 'mg_loop'
            for tag,z in d.groupby('tag'):
                stats=z.median(numeric_only=True).to_dict()
                hits=raw[raw.tag==tag].checked.sum()
                totals.append(dict(folder=folder,tag=tag,hits=hits,tests=len(raw[raw.tag==tag]),maxblock=z.block.max(),
                                   **{k:v for k,v in stats.items() if k not in ['case','rep']}))
            for base in ([fastest,'plain_loop'] if s==1 else [fastest,'add_loop']):
                for metric in ('total_s','incl_build_s','k','fine_mv'):
                    table=d.pivot(index='case',columns='tag',values=metric).sort_index()
                    for other in table:
                        if other==base or not raw[raw.tag==other].checked.all():continue
                        r=(table[other]/table[base]).to_numpy()
                        rng=np.random.default_rng(20261213)
                        idx=np.hstack([rng.integers(i,i+12,(10000,12)) for i in [0,12]])
                        lo,hi=np.quantile(np.median(r[idx],axis=1),[.025,.975])
                        paired.append(dict(folder=folder,scale=s,base=base,other=other,metric=metric,ratio=np.median(r),
                                           lo=lo,hi=hi,wins=(r>1).sum(),id_ratio=np.median(r[:12]),hard_ratio=np.median(r[12:])))
    df=pd.DataFrame(totals)
    pair=pd.DataFrame(paired)
    if 'matched' in folders:
        df.to_csv(D/'summary.csv',index=False)
        pair.to_csv(D/'paired.csv',index=False)
        pd.concat(all_data).to_csv(D/'by_case.csv',index=False)
    print(df[['folder','scale','tag','hits','k','fine_mv','network','total_s','incl_build_s','u_pct','q_pct']].round(5).to_string(index=False))
    print(pair[(pair.folder==folders[-1])&(pair.metric=='total_s')].round(3).to_string(index=False))
    return df,pair
if __name__=='__main__':
    import sys
    summarize(sys.argv[1:] or ['matched'])
