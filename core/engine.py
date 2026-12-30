"""Chapter 4. Run from this directory. All layer indices are zero based."""
import os
import argparse,sys,json,time,hashlib,joblib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from core.prepare import D,norm
L=['','A1','A2','B1','B2','C1','C2']
def prompt(x,t):
    return f"Rewrite the following English text for CEFR {L[t]} learners. Preserve facts, names and meaning. Only output the rewritten text.\n{x}"
def save(df,p):
    tmp=p.with_suffix('.tmp')
    df.to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(p)
def setup(a):
    global df,R,control,judge
    df=pd.read_csv(D/'all.csv')
    R=Path(a.run);R.mkdir(exist_ok=True)
    control=joblib.load(D/'readme.joblib')
    judge=joblib.load(D/'cefr.joblib')
    assert list(control.classes_)==list(range(1,7))
    conf=dict(sts=os.environ.get('STS_LOCAL_PATH'),controller=a.controller,evaluator=a.evaluator,model=a.model,quant=a.quant,seed=a.seed,data=hashlib.sha256((D/'all.csv').read_bytes()).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    p=R/'config.json'
    if p.exists() and json.loads(p.read_text())!=conf:sys.exit('Model/data/code changed: choose another --run')
    p.write_text(json.dumps(conf))
def grade(x):
    p=control.predict_proba([x])[0]
    return int(p.argmax()+1),float(p@np.arange(1,7))
def load(a):
    global torch,m,tok,device,layers,st
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(a.seed)
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float32 if device=='cpu' else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    kw={}
    if a.quant:
        if device=='cpu':sys.exit('NF4 needs CUDA in this project')
        kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=dtype)
    tok=AutoTokenizer.from_pretrained(a.model)
    m=AutoModelForCausalLM.from_pretrained(a.model,device_map={'':device},torch_dtype=dtype,**kw).eval()
    layers=m.model.layers
    st=SentenceTransformer(os.environ['STS_LOCAL_PATH'],device='cpu')
    print(device,dtype,len(layers),getattr(m.config,'_commit_hash',None))
def sim(x,y):
    e=st.encode([x,y],normalize_embeddings=True,show_progress_bar=False)
    return float(e[0]@e[1])
def generate(q,layer=0,v=None,g=0):
    ids=tok.apply_chat_template([dict(role='user',content=q)],add_generation_prompt=True,return_tensors='pt').to(device)
    handle=None
    if g:
        delta=torch.as_tensor(v,device=device)*float(g)
        def hook(module,inputs,out):
            z=out[0] if isinstance(out,tuple) else out
            h=z.clone()
            h[:,-1,:]+=delta.to(h)
            return (h,)+out[1:] if isinstance(out,tuple) else h
        handle=layers[layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            o=m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=96,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
        return tok.decode(o[0,ids.shape[1]:],skip_special_tokens=True).strip()
    finally:
        if handle is not None:handle.remove()
def features(x):
    ids=tok(x,return_tensors='pt',add_special_tokens=False,truncation=True,max_length=256).input_ids.to(device)
    captured={}
    def make(i):
        def hook(module,inputs,out):
            z=(out[0] if isinstance(out,tuple) else out)[0].float()
            captured[i]=(z.mean(0),z.norm(dim=-1).median())
        return hook
    handles=[block.register_forward_hook(make(i)) for i,block in enumerate(layers)]
    try:
        with torch.inference_mode():m.model(input_ids=ids,use_cache=False)
        return np.stack([torch.stack([captured[i][j] for i in range(len(layers))]).cpu().numpy() for j in [0]])[0],torch.stack([captured[i][1] for i in range(len(layers))]).cpu().numpy()
    finally:
        for h in handles:h.remove()
def pool(s,c,a):
    d=df[(df.corpus==c)&(df.split==s)&(df.level>=4)]
    if s=='train':return d.sample(frac=1,random_state=a.seed)
    return d.groupby('level').head(a.n) if a.n else d
def pairs(a):
    path=R/'pairs.csv'
    rows=pd.read_csv(path,keep_default_na=False).to_dict('records') if path.exists() else []
    done={r['hard'] for r in rows}
    for x in pool('train','readme',a).head(a.n).text:
        if x in done:continue
        y=generate(prompt(x,2))
        score=sim(x,y) if y else 0
        gap=grade(x)[1]-grade(y)[1]
        rows.append(dict(hard=x,easy=y,similarity=score,gap=gap,keep=int(score>=.70 and gap>0 and norm(x)!=norm(y))))
        save(pd.DataFrame(rows),path)
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def fit(a):
    tr=df.query('corpus=="readme" and split=="train"')
    if a.unpaired:
        hard=tr.query('level>=4').sample(frac=1,random_state=a.seed).text.tolist()
        easy=tr.query('level<=2').sample(frac=1,random_state=a.seed).text.tolist()
        ps=list(zip(hard,easy))[:a.n]
    else:
        p=pd.read_csv(R/'pairs.csv',keep_default_na=False).query('keep==1')
        ps=list(zip(p.hard,p.easy))[:a.n]
        if any(x not in set(tr.text) or not norm(y) or norm(y) in set(df[df.split!='train'].text.map(norm)) for x,y in ps):sys.exit('Invalid or overlapping pairs')
    if len(ps)<2:sys.exit('Need at least two retained pairs')
    dif=[];sc=[]
    for x,y in ps:
        h,s=features(x);e,b=features(y);dif.append(e-h);sc.extend([s,b])
    v=unit(np.mean(dif,0));scale=np.median(sc,0)
    rnd=unit(np.random.default_rng(a.seed).normal(size=v.shape)).astype('float32')
    dev=df.query('corpus=="readme" and split=="dev"')
    H=np.stack([features(x)[0] for x in dev.text])
    mask=(dev.level!=3).values;labels=(dev.level.values[mask]<=2)
    rows=[]
    for i in range(len(v)):
        scores=H[:,i]@v[i]
        rows.append(dict(layer=i,auc=roc_auc_score(labels,scores[mask]),random_auc=roc_auc_score(labels,H[mask,i]@rnd[i]),length_auc=roc_auc_score(labels,-dev.text.str.split().str.len().values[mask]),rho=spearmanr(scores,dev.level).statistic))
    save(pd.DataFrame(rows),R/'layers.csv')
    np.savez(R/'directions.npz',v=v,rnd=rnd,scale=scale,count=len(ps))
    print('pairs',len(ps),'best dev layers',pd.DataFrame(rows).nlargest(3,'auc'))
def strength(method,d,k,cap):
    if method=='static':return np.sign(d)*min(cap,k)
    if method=='oneway':d=max(0,d)
    if method in ['dynamic','random','oneway','unguarded']:return np.clip(k*d,-cap,cap)
    return 0.
def run(a):
    sweep=a.mode=='sweep'
    split='dev' if sweep else a.split
    f=R/(a.mode+'_'+a.corpus+'_'+split+'.csv')
    z=np.load(R/'directions.npz')
    groups=np.array_split(np.arange(len(z['v'])),3)
    auc=pd.read_csv(R/'layers.csv').auc.values
    chosen=[int(g[auc[g].argmax()]) for g in groups]
    layer=a.layer if a.layer is not None else int(auc.argmax())
    if not sweep and split=='test' and a.layer is None:sys.exit('Specify --layer from dev sweep first')
    settings=[layer,a.k,a.cap,a.tol,a.targets,hashlib.sha256((R/"pairs.csv").read_bytes()).hexdigest() if (R/"pairs.csv").exists() else "",hashlib.sha256((R/'directions.npz').read_bytes()).hexdigest()]
    cfg=f.with_suffix('.json')
    if cfg.exists() and json.loads(cfg.read_text())!=settings:sys.exit('Settings changed: use a new run directory')
    cfg.write_text(json.dumps(settings))
    rows=pd.read_csv(f,keep_default_na=False).to_dict('records') if f.exists() else []
    done={(r['x'],r['target'],r['method']) for r in rows}
    # Optional training-only demonstrations
    pp=R/'pairs.csv'
    examples=pd.read_csv(pp,keep_default_na=False).query('keep==1').head(2) if pp.exists() else []
    for row in pool(split,a.corpus,a).itertuples():
      x=row.text
      for t in map(L.index,a.targets.split(',')):
        if t>=row.level:continue
        if (x,t,("rnd_"+str(chosen[-1])+"_0.1") if sweep else "unguarded") in done:continue
        def record(name,y,secs,raw=None,gamma=0):
            if (x,t,name) in done:return
            valid=bool(norm(y))
            p=int(judge.predict([y])[0]) if valid else 0
            rows.append(dict(x=x,source=row.level,target=t,method=name,y=y,raw=y if raw is None else raw,gamma=gamma,seconds=secs,pred=p,control=grade(y)[0] if valid else 0,sts=sim(x,y) if valid else 0,valid=int(valid),copy=int(norm(x)==norm(y))))
            done.add((x,t,name))
        q=prompt(x,t)
        start=time.perf_counter();y=generate(q);base=time.perf_counter()-start
        if sweep:
            record('zero',y,base)
            for i in chosen:
                for g in [-.1,-.05,-.01,.01,.05,.1]:
                    for key in ['v','rnd']:
                        name=f'{key}_{i}_{g}'
                        if (x,t,name) in done:continue
                        start=time.perf_counter();out=generate(q,i,z[key][i]*z['scale'][i],g)
                        record(name,out,time.perf_counter()-start,gamma=g)
        else:
            record('zero',y,base);record('copy',x,0)
            if len(examples):
                demo=''.join(f'Input: {r.hard}\nOutput ({L[grade(r.easy)[0]]}): {r.easy}\n' for r in examples.itertuples())
                start=time.perf_counter();out=generate(demo+q);record('few',out,time.perf_counter()-start)
            start=time.perf_counter();out=x
            for j in range(row.level-1,t-1,-1):out=generate(prompt(out,j))
            record('sequential',out,time.perf_counter()-start)
            current,expect=grade(y)
            err=expect-t
            d=np.sign(current-t)*max(.1,abs(err)) if np.sign(err)==np.sign(current-t) else .1*np.sign(current-t)
            for name in ['regen','prompt','static','dynamic','random','oneway','unguarded']:
                if (x,t,name) in done:continue
                start=time.perf_counter();g=strength(name,d,a.k,a.cap)
                out=raw=y
                if current!=t or not norm(y):
                    feedback='' if name=='regen' else f'The draft was rated {L[current]}. Make it {"easier" if current>t else "more advanced"} to reach {L[t]}. '
                    query=q+'\nDraft: '+y+'\n'+feedback+'Revise the draft using the source. Output the revision only.'
                    key='rnd' if name=='random' else 'v'
                    raw=generate(query,layer,z[key][layer]*z['scale'][layer],g)
                    if norm(raw) and (not norm(y) or abs(grade(raw)[0]-t)<abs(current-t)) and (name=='unguarded' or sim(x,raw)>=sim(x,y)-a.tol):out=raw
                record(name,out,base+time.perf_counter()-start,raw,g)
        save(pd.DataFrame(rows),f);print(f,len(rows),flush=True)
def report(a):
    import matplotlib.pyplot as plt
    f=Path(a.file)
    r=pd.read_csv(f,keep_default_na=False)
    if a.bert:
        from bert_score import score
        r['BS_F1']=score(r.y.tolist(),r.x.tolist(),lang='en',model_type=os.environ['BERTSCORE_LOCAL_PATH'],num_layers=17,rescale_with_baseline=True,baseline_path=os.environ['BS_BASELINE'],device=os.getenv('BS_DEVICE','cpu'),batch_size=4)[2].numpy()*100
    if a.external:
        ext=pd.read_csv(a.external)
        assert set(['x','target','y','seconds'])<=set(ext.columns)
        assert not ext.duplicated(['x','target']).any()
        assert set(zip(ext.x,ext.target))==set(zip(r.x,r.target))
        from sentence_transformers import SentenceTransformer
        global st
        st=SentenceTransformer(os.environ['STS_LOCAL_PATH'],device='cpu')
        ext=ext.merge(r[r.method=='zero'][['x','target','source']],on=['x','target'])
        ext['method']='IAPS';ext['pred']=judge.predict(ext.y);ext['valid']=1
        ext['sts']=[sim(x,y) for x,y in zip(ext.x,ext.y)]
        ext['copy']=[int(norm(x)==norm(y)) for x,y in zip(ext.x,ext.y)]
        if a.bert:ext['BS_F1']=score(ext.y.tolist(),ext.x.tolist(),lang='en',model_type=os.environ['BERTSCORE_LOCAL_PATH'],num_layers=17,rescale_with_baseline=True,baseline_path=os.environ['BS_BASELINE'],device=os.getenv('BS_DEVICE','cpu'),batch_size=4)[2].numpy()*100
        r=pd.concat([r,ext],ignore_index=True)
    r['gap']=r.pred-r.target;r['span']=r.source-r.target
    r['exact']=(r.gap==0)*100
    b=r[r.method=='zero'][['x','target','exact','sts']].rename(columns={'exact':'base','sts':'initial'})
    r=r.merge(b,on=['x','target'],validate='many_to_one')
    out=f.parent/(f.stem+'_report');out.mkdir(exist_ok=True)
    save(r,out/'cases.csv')
    for field in ['method','target','span']:
        stats=[]
        for keys,g in r.groupby(['method'] if field=='method' else ['method',field]):
            valid=g[g.valid==1];e=valid.gap
            stats.append(dict(method=keys[0],group=keys[-1],N=len(g),exact=g.exact.mean(),adj=100*(g.gap.abs()<=1).mean(),RMSE=np.sqrt((e**2).mean()),MAE=e.abs().mean(),rho=spearmanr(valid.pred,valid.target).statistic if valid.target.nunique()>1 and valid.pred.nunique()>1 else np.nan,mean_level=valid.pred.mean(),too_hard=100*(e>0).mean(),too_easy=100*(e<0).mean(),CSR=g[g.base==0].exact.mean(),lost=g[g.base==100].exact.eq(0).mean()*100,STS=g.sts.mean()*100,deltaSTS=(g.sts-g.initial).mean()*100,BS_F1=g.BS_F1.mean() if 'BS_F1' in g else np.nan,copy_pct=g['copy'].mean()*100,invalid_pct=100*(1-g.valid.mean()),seconds=g.seconds.mean()))
        table=pd.DataFrame(stats);save(table,out/(field+'.csv'))
        if field=='method' and len(table)<20:
            table.set_index('method')[['exact','adj','STS']].plot.bar(figsize=(10,5));plt.tight_layout();plt.savefig(out/'quality.png',dpi=220);plt.close()
    if (R/'layers.csv').exists():
        pd.read_csv(R/'layers.csv').plot(x='layer',y=['auc','random_auc','length_auc']);plt.tight_layout();plt.savefig(out/'layers.png',dpi=220);plt.close()
    if r.method.str.startswith('v_').any():
        for name,g in r[r.method.str.startswith(('v_','rnd_'))].groupby(r.method.str.rsplit('_',n=1).str[0]):
            h=g.groupby('gamma').pred.mean();h.loc[0]=r[r.method=='zero'].pred.mean();h.sort_index().plot(marker='.',label=name)
        plt.legend();plt.ylabel('Mean predicted level');plt.tight_layout();plt.savefig(out/'sweep.png',dpi=220);plt.close()
    if not r.method.str.startswith('v_').any():
        for (method,level),g in r.groupby(['method','source']):
            dest=out/'wide'/method;dest.mkdir(parents=True,exist_ok=True)
            tab=g.pivot(index='x',columns='target',values='y').rename(columns=lambda t:f'llm_gene_CEFR{int(t)}')
            tab.index.name='Sentence'
            tab=tab.reindex(g.x.drop_duplicates().tolist()).reset_index()
            tab.insert(1,'Rating',int(level))
            save(tab,dest/f'en_few-shot_beginCEFR{int(level)}.csv')
    print(out)
class HFGrade:
    classes_=np.arange(1,7)
    def __init__(self,path):
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        self.t=AutoTokenizer.from_pretrained(path)
        self.m=AutoModelForSequenceClassification.from_pretrained(path).eval()
        assert self.m.config.num_labels==6
        print(path,self.m.config.id2label,'REQUIRED order: A1 A2 B1 B2 C1 C2')
    def predict_proba(self,texts):
        import torch
        with torch.inference_mode():
            return self.m(**self.t(list(texts),padding=True,truncation=True,max_length=512,return_tensors='pt')).logits.softmax(-1).numpy()
    def predict(self,texts):return self.predict_proba(texts).argmax(1)+1
def main():
    global control,judge
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['pairs','fit','sweep','run','report'])
    for key,val in dict(model='Qwen/Qwen2.5-0.5B-Instruct',run='pilot',seed=42,n=10,targets='A1,A2,B1',k=.03,cap=.06,tol=.03,split='dev',corpus='readme',file='',external='',controller='',evaluator='').items():p.add_argument('--'+key,default=val,type=type(val))
    p.add_argument('--layer',type=int)
    for arg in ['quant','unpaired','bert']:p.add_argument('--'+arg,action='store_true')
    a=p.parse_args()
    if a.n<0 or a.cap<0 or a.k<0:sys.exit('Invalid settings')
    if a.controller and a.controller==a.evaluator:sys.exit('Choose independent graders')
    setup(a)
    if a.controller:control=HFGrade(a.controller)
    if a.evaluator:judge=HFGrade(a.evaluator)
    if a.mode=='report':report(a)
    else:
        load(a)
        dict(pairs=pairs,fit=fit,sweep=run,run=run)[a.mode](a)

if __name__=='__main__':main()
