"""Independent control model. Never load test rows into training."""
import os,torch,pandas as pd
from transformers import AutoTokenizer,AutoModelForSequenceClassification,set_seed
from pathlib import Path
set_seed(42)
root=os.environ['CONTROL_BASE']
dest=Path(os.environ['CONTROL_LOCAL_PATH'])
if dest.exists():raise SystemExit('Choose a fresh CONTROL_LOCAL_PATH for training')
dev='cuda' if torch.cuda.is_available() else 'cpu'
tok=AutoTokenizer.from_pretrained(root)
model=AutoModelForSequenceClassification.from_pretrained(root,num_labels=6,ignore_mismatched_sizes=True).to(dev)
opt=torch.optim.AdamW(model.parameters(),lr=2e-5)
df=pd.read_csv('data/all.csv')
train=df.query('split=="train" and corpus=="cefr"')
val=df.query('split=="dev" and corpus=="cefr"')
def batches(d):
    for i in range(0,len(d),16):
        b=d.iloc[i:i+16]
        yield tok(b.text.tolist(),padding=True,truncation=True,max_length=128,return_tensors='pt').to(dev),torch.tensor(b.level.values-1,device=dev,dtype=torch.long)
best=-1
for epoch in range(4):
    model.train()
    for x,y in batches(train.sample(frac=1,random_state=epoch)):
        opt.zero_grad();loss=model(**x,labels=y).loss;loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval();hits=0
    with torch.no_grad():
        for x,y in batches(val):hits+=int((model(**x).logits.argmax(-1)==y).sum())
    print(epoch,'dev exact',hits/len(val),flush=True)
    if hits>best:
        best=hits;model.save_pretrained(dest);tok.save_pretrained(dest)
