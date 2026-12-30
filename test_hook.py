"""Local CPU sanity check, no weights downloaded."""
import torch,numpy as np
from transformers import LlamaConfig,LlamaForCausalLM
from core import engine as e
torch.manual_seed(13)
e.torch=torch
e.device='cpu'
e.m=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=32,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,intermediate_size=64,bos_token_id=1,eos_token_id=2,pad_token_id=0)).eval()
e.layers=e.m.model.layers
class Tokens:
    eos_token_id=2
    def apply_chat_template(self,*args,**kwargs):return torch.tensor([[1,3,5,8]])
    def __call__(self,*args,**kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(input_ids=self.apply_chat_template())
    def decode(self,x,**kwargs):return x.tolist()
e.tok=Tokens()
h,s=e.features('test')
assert h.shape==(3,32) and s.shape==(3,)
a=e.generate('test')
b=e.generate('test',1,np.ones(32),1.)
assert a!=b and a==e.generate('test')
print('PASS: toy Llama CPU, intervening and removing hook')
