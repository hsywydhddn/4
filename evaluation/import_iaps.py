import pandas as pd,sys
from pathlib import Path
rows=[]
for level in [4,5,6]:
    d=pd.read_csv(Path(sys.argv[1])/f'en_few-shot_beginCEFR{level}.csv',keep_default_na=False)
    for t in [1,2,3]:
        for x,y in zip(d.Sentence,d[f'llm_gene_CEFR{t}']):
            if not y.strip():raise ValueError('empty IAPS output')
            rows.append([x,t,y,None])
pd.DataFrame(rows,columns=['x','target','y','seconds']).to_csv(sys.argv[2],index=False)
