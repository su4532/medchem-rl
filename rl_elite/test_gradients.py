"""Tiny random Qwen model tests: no pretrained weights or scientific claims."""
import json
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from train import advantages, surrogate, token_logps


def main():
    torch.manual_seed(17)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=48,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        attention_dropout=0.,pad_token_id=0,eos_token_id=2))
    model.eval()
    records=[([1,3,4],[7,8,2]),([1,9,10,11],[12,2])]
    old=[token_logps(model,p,c).detach() for p,c in records]
    assert torch.allclose(old[0],token_logps(model,*records[0]),atol=1e-7)
    # Independently score every token one prefix at a time.
    for (p,c),expected in zip(records,old):
        vals=[]
        for i,t in enumerate(c):
            ids=torch.tensor([p+c[:i]])
            vals.append(model(ids,use_cache=False).logits[0,-1].log_softmax(-1)[t])
        assert torch.allclose(torch.stack(vals),expected,atol=1e-6)
    # Reward is attached to both isolated turns, not only the last one.
    for index in range(2):
        model.zero_grad(set_to_none=True)
        loss=surrogate(token_logps(model,*records[index]),old[index],.75,256)
        loss.backward()
        norm=sum(float(p.grad.square().sum()) for p in model.parameters() if p.grad is not None)**.5
        assert norm>0
    a=advantages([1,0,0,0]); assert a==[.75,-.25,-.25,-.25]
    assert advantages([0,0,0,0])==[0,0,0,0]
    assert advantages([1,1,1,1])==[0,0,0,0]
    scores=torch.tensor([-1.,-2.],requires_grad=True)
    surrogate(scores,scores.detach(),.75,256).backward()
    assert (scores.grad<0).all()  # Gradient descent increases successful likelihood.
    scores=torch.tensor([-1.,-2.],requires_grad=True)
    surrogate(scores,scores.detach(),-.25,256).backward()
    assert (scores.grad>0).all()
    # Extra copies of earlier turns cannot affect independent turn-2 likelihood.
    unrelated=token_logps(model,[1,30,31],[32,2]); del unrelated
    assert torch.allclose(old[1],token_logps(model,*records[1]),atol=1e-7)
    # Demonstrate that naive concatenation would change the conditional distribution.
    bad=token_logps(model,records[0][0]+records[0][1]+records[1][0],records[1][1])
    assert not torch.allclose(old[1],bad,atol=1e-5)
    print(json.dumps(dict(status="passed",checks=["teacher-forced vs prefix token likelihoods", "both turns receive terminal credit", "successful and unsuccessful gradient signs", "uniform reward zero advantages", "isolated attention boundaries", "completion-only loss indexing"])))


if __name__=="__main__": main()
