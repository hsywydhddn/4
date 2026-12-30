"""Summarize gap sign before/after revision and align results by input."""
import sys,pandas as pd
from pathlib import Path
p=Path(sys.argv[1]);d=pd.read_csv(p,keep_default_na=False)
v=d.query('valid==1')
print(pd.crosstab(v.method,v.gap))
t=v.pivot(index=['x','target'],columns='method',values='gap')
if {'zero','dynamic'}<=set(t.columns):
    print(pd.crosstab(t.zero,t.dynamic))
    t.to_csv(p.parent/'gap_by_item.csv',encoding='utf-8-sig')
