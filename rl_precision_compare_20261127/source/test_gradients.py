"""Tiny random Qwen model tests: no pretrained weights or scientific claims."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, GenerationConfig

from train import Runner, advantages, surrogate, token_logps
from environment import Episode
from test_environment import fixture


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
    # Batched left-padding must preserve each original unpadded conditional.
    inputs=torch.tensor([[0,0,1,3,4],[1,9,10,11,12]])
    mask=inputs.ne(0).long()
    output=model.generate(input_ids=inputs,attention_mask=mask,generation_config=GenerationConfig(
        do_sample=True,temperature=1.,top_p=1.,top_k=0,pad_token_id=0,eos_token_id=2,
        max_new_tokens=5,return_dict_in_generate=True,output_scores=True))
    for lane,prompt in enumerate([[1,3,4],[1,9,10,11,12]]):
        completion=output.sequences[lane,5:].tolist()
        if 2 in completion:completion=completion[:completion.index(2)+1]
        sampled=torch.stack([output.scores[j][lane].log_softmax(-1)[token] for j,token in enumerate(completion)])
        assert torch.allclose(sampled,token_logps(model,prompt,completion),atol=1e-6)
    # Exercise divergent batched trajectories, terminal handling and completed reuse.
    with tempfile.TemporaryDirectory() as temp:
        row,data=fixture();row.update(environment_id="fixture",target="fixture")
        ids=Episode(row,data).to_id
        runner=Runner.__new__(Runner);runner.output=Path(temp);runner.behavior_version=0
        runner.args=SimpleNamespace(max_new_tokens=16);runner.data={"fixture":data}
        call=[0]
        def fake(observations):
            result=[]
            for lane,obs in enumerate(observations):
                if call[0]==0 and lane==0:
                    result.append(dict(text="Unfinished response",input_ids=[1],output_ids=[7],sampling_logps=[-.1],ended_with_eos=False,behavior_version=0))
                    continue
                if obs["stage"]=="branch":
                    measured=len(obs["assay_history"])
                    action=dict(action="branch",branch_compound_id=ids["0" if measured==1 else "3"],exact_jumps=3 if measured==1 else 2,rationale="Explore this branch.")
                else:
                    target="3" if len(obs["assay_history"])==1 else "5"
                    action=dict(action="assay",compound_id=ids[target],rationale="Measure this endpoint.")
                result.append(dict(text=json.dumps(action),input_ids=[1],output_ids=[2],sampling_logps=[-.1],ended_with_eos=True,behavior_version=0))
            call[0]+=1
            return result
        runner.decision_batch=fake
        folders=[Path(temp)/"sample-0",Path(temp)/"sample-1"]
        results,turns=runner.episode_batch(row,123,folders)
        assert [r["reward"] for r in results]==[0,1] and [len(x) for x in turns]==[1,4]
        assert results[0]["termination"]=="output_limit"
        before=call[0];again,_=runner.episode_batch(row,123,folders)
        assert again==results and call[0]==before
    print(json.dumps(dict(status="passed",checks=["teacher-forced vs prefix token likelihoods", "both turns receive terminal credit", "successful and unsuccessful gradient signs", "uniform reward zero advantages", "isolated attention boundaries", "completion-only loss indexing", "batched left-padding likelihood equality", "divergent batched episodes and completed resume"])))


if __name__=="__main__": main()
