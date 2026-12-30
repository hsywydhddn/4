from pathlib import Path
import pandas as pd,re,joblib
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
D=Path('data')
def norm(s):return re.sub(r'\W','',s.casefold())
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    rows=[]
    for c,name in [('readme','readme'),('cefr','CEFR-SP')]:
        for split in ['train','dev','test']:
            suffix='val' if c=='readme' and split=='dev' else split
            f=Path('data/en')/f'{name}_en_{suffix}.csv'
            d=pd.read_csv(f)[['Sentence','Rating']].copy()
            d.columns=['text','level']
            assert d.level.isin(range(1,7)).all() and not d.text.isna().any()
            d['corpus']=c;d['split']=split
            rows.append(d)
    df=pd.concat(rows,ignore_index=True)
    held=set(df[df.split!='train'].text.map(norm))
    df=df[(df.split!='train')|~df.text.map(norm).isin(held)].copy()
    df.to_csv(D/'all.csv',index=False)
    print(df.groupby(['corpus','split']).size())
    for c in ['readme','cefr']:
        t=df.query('corpus==@c and split=="train"')
        v=df.query('corpus==@c and split=="dev"')
        p=make_pipeline(TfidfVectorizer(ngram_range=(1,2),max_features=18000),LogisticRegression(max_iter=300,class_weight='balanced',C=6))
        p.fit(t.text,t.level);joblib.dump(p,D/(c+'.joblib'))
        print('Pilot only',c,accuracy_score(v.level,p.predict(v.text)))
