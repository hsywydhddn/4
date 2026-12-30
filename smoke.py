"""No neural model. Temporary integration test, never use as research data."""
from core import engine as e
import tempfile
from types import SimpleNamespace
import numpy as np
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    a=SimpleNamespace(run=tmp,model='TEST',controller='',evaluator='',seed=42,quant=False,n=3,targets='B1',corpus='readme',split='dev',mode='run',k=.03,cap=.06,tol=.03,layer=0,bert=False,external='',unpaired=True)
    e.setup(a)
    rng=np.random.default_rng(2)
    e.features=lambda x:(rng.normal(size=(6,8)),np.ones(6))
    e.generate=lambda *args:'This is a test.'
    e.sim=lambda x,y:.8
    e.pairs(a);e.fit(a)
    for mode in ['run','sweep']:
        a.mode=mode;e.run(a);a.file=str(Path(tmp)/(mode+'_readme_dev.csv'))
        e.report(a)
        if mode=='run':
            for level in [4,5,6]:
                f=Path(tmp)/'run_readme_dev_report'/'wide'/'dynamic'/f'en_few-shot_beginCEFR{level}.csv'
                assert {'Sentence','Rating','llm_gene_CEFR3'}<=set(e.pd.read_csv(f).columns)
        before=Path(a.file).read_bytes();e.run(a);assert before==Path(a.file).read_bytes()
    assert e.strength('dynamic',-3,.03,.06)==-.06
    assert e.strength('oneway',-1,.03,.06)==0
    print('PASS')
